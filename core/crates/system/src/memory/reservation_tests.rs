// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! PowerPC Book II reservation pairs across two guest cores. Keep each core on its
//! own host thread so a context switch cannot mask a missed ordinary store.

use super::{map::*, GuestMemory};
use frey_cpu::{
    interpreter::Interpreter,
    jit::{take_slow_work, Jit, SlowWork},
    memory::{LoadError, Memory, MemoryFault, RESERVATION_GRANULE},
    state::{cr, ThreadState},
};
use frey_gpu::bus::GpuBus;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    mpsc,
};
use std::time::{Duration, Instant};

const LOAD: u32 = PHYSICAL_64K_BASE + SIZE_64K;
const CONDITIONAL: u32 = LOAD + 8;
const STORE: u32 = LOAD + 16;
const PARTIAL: u32 = LOAD + 24;
const VIRTUAL: u32 = VIRTUAL_64K_BASE + 8 * PAGE_SIZE;
const OTHER: u32 = VIRTUAL + PAGE_SIZE;
const DATA: u32 = PHYSICAL_64K_BASE + 2 * SIZE_64K;
const RETRIES: usize = 1024;

struct Core {
    state: ThreadState,
    memory: GuestMemory,
    interpreter: Interpreter<GuestMemory>,
    jit: Option<Jit<GuestMemory>>,
}

impl Core {
    fn new(memory: GuestMemory, jit: bool) -> Self {
        Self {
            state: ThreadState::default(),
            memory,
            interpreter: Interpreter::new(),
            jit: jit.then(Jit::new),
        }
    }

    fn run(&mut self, pc: u32) -> SlowWork {
        take_slow_work();
        self.state.pc = pc;
        let (steps, exit) = match &mut self.jit {
            Some(jit) => jit.run(&mut self.state, &mut self.memory, 1),
            None => self.interpreter.run(&mut self.state, &mut self.memory, 1),
        };
        let work = take_slow_work();
        assert!(exit.is_none(), "{pc:#x}: {exit:?}");
        if let Some(jit) = self.jit.as_ref().filter(|_| matches!(pc, STORE | PARTIAL)) {
            // With a budget of one, only a compiled block also retires its branch.
            // This core runs only the store, so the memory access must be its own.
            assert_eq!(steps, 2);
            assert!(jit.statistics().memory_accesses > 0);
            assert_eq!(work.fallbacks, 0);
        } else {
            assert!(steps == 1 || (self.jit.is_some() && steps == 2));
        }
        work
    }

    fn reserve(&mut self, address: u32) -> u64 {
        self.state.gpr[4] = u64::from(address);
        self.run(LOAD);
        self.state.gpr[3]
    }

    fn conditional(&mut self, address: u32, value: u64) -> bool {
        self.state.gpr[4] = u64::from(address);
        self.state.gpr[3] = value;
        self.run(CONDITIONAL);
        self.state.cr_field(0) & cr::EQ != 0
    }
}

fn program(wide: bool) -> GuestMemory {
    install_program(GuestMemory::with_tracked_reservations(), wide)
}

fn install_program(mut memory: GuestMemory, wide: bool) -> GuestMemory {
    // lwarx/ldarx r3,0,r4; stwcx./stdcx. r3,0,r4; stw/std and sth/stw r6,0(r4).
    // A branch to itself ends each block before the next operation.
    let words = if wide {
        [0x7C60_20A8, 0x7C60_21AD, 0xF8C4_0000, 0x90C4_0000]
    } else {
        [0x7C60_2028, 0x7C60_212D, 0x90C4_0000, 0xB0C4_0000]
    };
    for (pc, word) in [LOAD, CONDITIONAL, STORE, PARTIAL].into_iter().zip(words) {
        memory.write_u32(pc, word).unwrap();
        memory.write_u32(pc + 4, 0x4800_0000).unwrap();
    }
    memory
}

fn check(wide: bool, jit: bool) {
    let mut memory = program(wide);
    memory.map(VIRTUAL_64K_BASE, SIZE_64K).unwrap();
    let physical = memory.translate(VIRTUAL, false).unwrap() as u32;
    let data = physical_to_window(physical, PHYSICAL_64K_BASE);
    let alias = physical_to_window(physical, PHYSICAL_16M_BASE);
    let mut gpu = memory.gpu_view();
    let mut reader = Core::new(memory.view(), jit);
    if reader.jit.as_ref().is_some_and(|jit| !jit.enabled()) {
        return;
    }
    let initial: u64 = if wide {
        0x0123_4567_89AB_CDEF
    } else {
        0x89AB_CDEF
    };
    let changed = initial ^ if wide { 1 << 48 } else { 1 << 16 };
    let read = |memory: &mut GuestMemory| {
        if wide {
            memory.read_u64(data).unwrap()
        } else {
            u64::from(memory.read_u32(data).unwrap())
        }
    };
    std::thread::scope(|scope| {
        // If either core panics, dropping its channel end releases the other.
        let (send, requests) = mpsc::channel::<(u32, u32, u64)>();
        let (done, replies) = mpsc::channel();
        scope.spawn(move || {
            let mut writer = Core::new(memory, jit);
            for (pc, address, value) in requests {
                writer.state.gpr[4] = u64::from(address);
                writer.state.gpr[6] = value;
                writer.run(pc);
                done.send(()).unwrap();
            }
        });
        let write = |pc, address, value| {
            send.send((pc, address, value)).unwrap();
            replies.recv().unwrap();
        };
        // Warm the writer before reserving. Context switches in other tests may
        // independently lose reservations. Require eventual success without a write,
        // including across aliases of real_addr(EA) (Book II §3.3.2).
        let mut unexpected = Vec::new();
        for target in [data, alias] {
            write(STORE, data, initial);
            let stored = (0..RETRIES).any(|_| {
                assert_eq!(reader.reserve(data), initial);
                reader.conditional(target, initial + 1)
            });
            if !stored {
                unexpected.push(("uncontended failure", target));
            }
            assert_eq!(read(&mut reader.memory), initial + u64::from(stored));
        }
        let mut invalidates = |kind, address, expected, store: &mut dyn FnMut(&mut GuestMemory)| {
            for _ in 0..4 {
                write(STORE, data, initial);
                assert_eq!(reader.reserve(data), initial);
                store(&mut reader.memory);
                assert_eq!(read(&mut reader.memory), expected);
                if reader.conditional(data, initial + 1) {
                    unexpected.push((kind, address));
                    break;
                }
                assert_eq!(read(&mut reader.memory), expected);
            }
        };
        for address in [
            data,
            alias,
            physical_to_window(physical, PHYSICAL_4K_BASE),
            VIRTUAL,
        ] {
            invalidates("changed", address, changed, &mut |_| {
                write(STORE, address, changed)
            });
            invalidates("restored", address, initial, &mut |memory| {
                write(STORE, address, changed);
                assert_eq!(read(memory), changed);
                write(STORE, address, initial);
            });
            invalidates("same", address, initial, &mut |_| {
                write(STORE, address, initial)
            });
        }
        let half = if wide { 4 } else { 2 };
        for (address, value) in [(alias, initial >> (8 * half)), (alias + half, initial)] {
            invalidates("same half", address, initial, &mut |_| {
                write(PARTIAL, address, value)
            });
        }
        invalidates("GPU", physical, initial, &mut |_| {
            gpu.write_bytes(physical, &initial.to_be_bytes()[if wide { 0 } else { 4 }..]);
        });
        assert!(unexpected.is_empty(), "reservation errors: {unexpected:x?}");
    });
}

#[test]
fn ordinary_stores_invalidate_word_reservations() {
    check(false, false);
}

#[test]
fn ordinary_stores_invalidate_doubleword_reservations() {
    check(true, false);
}

#[test]
fn jit_stores_invalidate_word_reservations() {
    check(false, true);
}

#[test]
fn jit_stores_invalidate_doubleword_reservations() {
    check(true, true);
}

#[test]
fn concurrent_conditional_stores_of_the_reserved_value_cannot_both_succeed() {
    for wide in [false, true] {
        for (jit, peer) in [(false, false), (true, true), (true, false)] {
            race_same_value(program(wide), jit, peer);
            race_same_value(install_program(GuestMemory::new(), wide), jit, peer);
        }
    }
}

fn race_same_value(memory: GuestMemory, jit: bool, peer: bool) {
    let tracked = memory.tracks_reservations();
    let first = Core::new(memory.view(), jit);
    if first.jit.as_ref().is_some_and(|jit| !jit.enabled()) {
        return;
    }
    // Each even arrival releases the pair. Bound the wait if a peer panics.
    let arrivals = AtomicUsize::new(0);
    let meet = || {
        let arrival = arrivals.fetch_add(1, Ordering::AcqRel) + 1;
        let start = Instant::now();
        while arrival % 2 == 1 && arrivals.load(Ordering::Acquire) == arrival {
            assert!(start.elapsed() < Duration::from_secs(5), "missing peer");
            std::hint::spin_loop();
        }
    };
    let race = |mut core: Core| {
        std::array::from_fn::<_, 512, _>(|_| {
            let value = core.reserve(DATA);
            meet();
            let success = core.conditional(DATA, value);
            meet(); // No load of the next round overlaps a store of this round.
            success
        })
    };
    std::thread::scope(|scope| {
        let other = scope.spawn(move || race(Core::new(memory, peer)));
        let a = race(first);
        let b = other.join().unwrap();
        assert!(
            a.into_iter()
                .zip(b)
                .all(|(a, b)| if tracked { !(a && b) } else { a != b }),
            "jit={jit} peer={peer}"
        );
    });
}

#[test]
fn unmap_cannot_recycle_a_frame_while_a_conditional_is_committing() {
    let mut memory = GuestMemory::new();
    if memory.tracks_reservations() {
        return;
    }
    memory.map(VIRTUAL, PAGE_SIZE).unwrap();
    let token = memory.load_reserved(VIRTUAL, 4).unwrap();
    let clock = memory.reservation_clock().clone();
    let (done, finished) = mpsc::channel();
    std::thread::scope(|scope| {
        let early = {
            // Simulate preemption between validating the mapping and the data CAS.
            let _pending = clock.claim(&token).unwrap();
            scope.spawn(move || {
                memory.unmap(VIRTUAL, PAGE_SIZE);
                memory.map(VIRTUAL, PAGE_SIZE).unwrap();
                done.send(()).unwrap();
            });
            let start = Instant::now();
            while clock.current() == token.generation {
                assert!(start.elapsed() < Duration::from_secs(2));
                std::thread::yield_now();
            }
            finished.recv_timeout(Duration::from_millis(30)).is_ok()
        };
        assert!(
            !early,
            "the original writer could still write into the new mapping"
        );
        finished.recv_timeout(Duration::from_secs(2)).unwrap();
    });
}

#[test]
fn conditional_store_can_use_an_alias_of_the_reserved_bytes() {
    for jit in [false, true] {
        for wide in [false, true] {
            let mut memory = install_program(GuestMemory::new(), wide);
            memory.map(VIRTUAL, PAGE_SIZE).unwrap();
            let frame = memory.translate(VIRTUAL, false).unwrap() as u32;
            let alias = physical_to_window(frame, PHYSICAL_4K_BASE);
            let mut core = Core::new(memory.view(), jit);
            assert_eq!(core.reserve(VIRTUAL), 0);
            assert!(!core.conditional(alias + 8, 1));
            assert_eq!(core.reserve(VIRTUAL), 0);
            assert!(core.conditional(alias, 2));
            assert_eq!(core.reserve(alias), 2);
            assert!(core.conditional(VIRTUAL, 3));
            assert_eq!(core.reserve(VIRTUAL), 3);
        }
    }
}

#[test]
fn conditional_stores_invalidate_the_physical_granule_through_aliases() {
    for jit in [false, true] {
        let mut memory = install_program(GuestMemory::new(), true);
        memory.map(VIRTUAL, PAGE_SIZE).unwrap();
        let frame = memory.translate(VIRTUAL, false).unwrap() as u32;
        let alias = physical_to_window(frame, PHYSICAL_4K_BASE);
        let mut core = Core::new(memory.view(), jit);
        let value = core.reserve(VIRTUAL);
        let other = memory.load_reserved(alias + 8, 4).unwrap();
        assert!(memory
            .store_conditional(alias + 8, 4, other, other.value)
            .unwrap());
        assert!(!core.conditional(VIRTUAL, value));
    }
}

#[test]
fn pending_conditional_excludes_only_its_own_granule_and_rolls_back_on_exit() {
    for jit in [false, true] {
        let mut memory = install_program(GuestMemory::new(), false);
        if memory.tracks_reservations() {
            return;
        }
        let mut core = Core::new(memory.view(), jit);
        let token = memory.load_reserved(DATA, 4).unwrap();
        let clock = memory.reservation_clock().clone();
        {
            let _pending = clock.claim(&token).unwrap();
            assert_eq!(core.reserve(DATA), token.value);
            assert!(!core.conditional(DATA, 1));
            let next = DATA + frey_cpu::memory::RESERVATION_GRANULE;
            let value = core.reserve(next);
            assert!(core.conditional(next, value));
        }
        assert!(memory.store_conditional(DATA, 4, token, 1).unwrap());
    }
}

#[test]
fn an_independent_granule_does_not_break_a_reservation() {
    for jit in [false, true] {
        for wide in [false, true] {
            let mut memory = install_program(GuestMemory::new(), wide);
            let mut core = Core::new(memory.view(), jit);
            for offset in [frey_cpu::memory::RESERVATION_GRANULE, PAGE_SIZE] {
                let value = core.reserve(DATA);
                let other = DATA + offset;
                let token = memory.load_reserved(other, 4).unwrap();
                assert!(memory.store_conditional(other, 4, token, 7).unwrap());
                assert!(core.conditional(DATA, value));
            }
        }
    }
}

fn expect_progress(memory: &mut GuestMemory, between: impl FnOnce()) {
    let token = memory.load_reserved(DATA, 4).unwrap();
    assert_eq!(token.size, 4);
    between();
    assert!(memory.store_conditional(DATA, 4, token, 1).unwrap());
    assert_eq!(memory.read_u32(DATA).unwrap(), 1);
}

#[test]
fn unrelated_ram_cannot_break_reservations_but_worker_views_share_them() {
    for jit in [false, true] {
        let mut a = install_program(GuestMemory::new(), false);
        let mut b = GuestMemory::new();
        b.map(VIRTUAL, PAGE_SIZE).unwrap();
        let mut core = Core::new(a.worker_view(), jit);
        assert_eq!(core.reserve(DATA), 0);
        let other = b.load_reserved(DATA, 4).unwrap();
        assert!(b.store_conditional(DATA, 4, other, 0).unwrap());
        assert!(core.conditional(DATA, 1));
        assert_eq!(core.reserve(DATA), 1);
        b.unmap(VIRTUAL, PAGE_SIZE);
        b.map(VIRTUAL, PAGE_SIZE).unwrap();
        assert!(core.conditional(DATA, 2));

        assert_eq!(core.reserve(DATA), 2);
        let shared = a.load_reserved(DATA, 4).unwrap();
        assert!(a.store_conditional(DATA, 4, shared, 2).unwrap());
        assert!(!core.conditional(DATA, 3));
        assert_eq!(a.read_u32(DATA), Ok(2));
    }
}

#[test]
fn a_cpu_cannot_carry_a_reservation_into_identical_ram() {
    for jit in [false, true] {
        let mut core = Core::new(install_program(GuestMemory::new(), true), jit);
        let mut other = install_program(GuestMemory::new(), true);
        // Compile both halves before switching the memory beneath this CPU.
        assert_eq!(core.reserve(DATA), 0);
        assert!(core.conditional(DATA, 0));
        let same = other.load_reserved(DATA, 8).unwrap();
        assert!(other.store_conditional(DATA, 8, same, 0).unwrap());
        assert_eq!(core.reserve(DATA), 0);
        std::mem::swap(&mut core.memory, &mut other);
        assert!(!core.conditional(DATA, 7));
        assert_eq!(core.memory.read_u64(DATA), Ok(0));
        assert_eq!(core.reserve(DATA), 0);
        assert!(core.conditional(DATA, 8));
        assert_eq!(other.read_u64(DATA), Ok(0));
    }
}

#[test]
fn replacing_ram_in_a_call_hook_ends_the_slice_before_the_conditional() {
    use frey_cpu::jit::{CallAnswer, SharedCodeCache};

    let mut jit = Jit::new();
    if !jit.enabled() {
        return;
    }
    for shared in [false, true] {
        let mut memory = install_program(GuestMemory::new(), false);
        let mut other = install_program(GuestMemory::new(), false);
        for m in [&mut memory, &mut other] {
            m.write_u32(LOAD + 4, 0x4400_0002).unwrap(); // sc
        }
        let mut state = ThreadState {
            pc: LOAD,
            ..Default::default()
        };
        state.gpr[4] = DATA.into();
        let mut swap = |state: &mut ThreadState, memory: &mut GuestMemory, _| {
            state.gpr[3] = 7;
            std::mem::swap(memory, &mut other);
            CallAnswer::Continue
        };
        if shared {
            let cache = SharedCodeCache::new(memory.view(), false);
            let mut worker = cache.worker();
            assert_eq!(
                worker.run_with_calls(&mut state, &mut memory, 8, Some(&mut swap)),
                (2, None)
            );
            assert_eq!(state.pc, CONDITIONAL);
            worker.run_with_calls(&mut state, &mut memory, 2, None);
        } else {
            assert_eq!(
                jit.run_with_calls(&mut state, &mut memory, 8, Some(&mut swap)),
                (2, None)
            );
            assert_eq!(state.pc, CONDITIONAL);
            jit.run(&mut state, &mut memory, 2);
        }
        assert_eq!(state.retired_instructions, 4);
        assert_eq!(state.cr_field(0) & cr::EQ, 0);
        assert_eq!(memory.read_u32(DATA), Ok(0));
        assert_eq!(other.read_u32(DATA), Ok(0));
    }
}

#[test]
fn recycling_another_watched_frame_preserves_a_strict_reservation() {
    let mut memory = GuestMemory::with_tracked_reservations();
    memory.map(VIRTUAL, 2 * PAGE_SIZE).unwrap();
    let mut mapper = memory.view();
    let kept = memory.load_reserved(VIRTUAL, 4).unwrap();
    let old = mapper.load_reserved(OTHER, 4).unwrap();
    mapper.unmap(OTHER, PAGE_SIZE);
    mapper.map(OTHER, PAGE_SIZE).unwrap();
    let fresh = mapper.load_reserved(OTHER, 4).unwrap();
    assert_eq!(fresh.physical, old.physical);
    assert_eq!(fresh.version, old.version);
    assert!(!mapper.store_conditional(OTHER, 4, old, 1).unwrap());
    assert!(memory.store_conditional(VIRTUAL, 4, kept, 2).unwrap());
    assert!(mapper.store_conditional(OTHER, 4, fresh, 3).unwrap());
}

#[test]
fn separate_strict_memories_do_not_share_a_watch_identity() {
    let mut a = GuestMemory::with_tracked_reservations();
    let mut b = GuestMemory::with_tracked_reservations();
    a.map(VIRTUAL, PAGE_SIZE).unwrap();
    b.map(VIRTUAL, PAGE_SIZE).unwrap();
    let first = a.load_reserved(VIRTUAL, 8).unwrap();
    let second = b.load_reserved(VIRTUAL, 8).unwrap();
    assert_eq!(first.physical, second.physical);
    assert!(!b.store_conditional(VIRTUAL, 8, first, 1).unwrap());
    b.unmap(VIRTUAL, PAGE_SIZE);
    assert!(a.store_conditional(VIRTUAL, 8, first, 2).unwrap());
}

#[test]
fn recycling_a_frame_allows_direct_access_but_rejects_the_previous_token() {
    let mut memory = GuestMemory::with_tracked_reservations();
    memory.map(VIRTUAL, PAGE_SIZE).unwrap();
    let old = memory.load_reserved(VIRTUAL, 4).unwrap();
    assert!(memory.with_direct_ram_words(VIRTUAL, 1, |_| ()).is_none());
    memory.unmap(VIRTUAL, PAGE_SIZE);
    memory.map(VIRTUAL, PAGE_SIZE).unwrap();
    assert!(memory.with_direct_ram_words(VIRTUAL, 1, |_| ()).is_some());
    // Arm the same physical word again. A missing watch cannot explain failure.
    let fresh = memory.load_reserved(VIRTUAL, 4).unwrap();
    assert_eq!((fresh.physical, fresh.value), (old.physical, old.value));
    assert_eq!(old.version, fresh.version);
    assert_ne!(old.generation, fresh.generation);
    assert!(!memory.store_conditional(VIRTUAL, 4, old, 1).unwrap());
    assert_eq!(memory.read_u32(VIRTUAL).unwrap(), 0);
    assert!(memory.store_conditional(VIRTUAL, 4, fresh, 2).unwrap());
}

fn check_remapped_reservation(jit: bool) {
    for wide in [false, true] {
        let mut memory = install_program(GuestMemory::new(), wide);
        memory.map(VIRTUAL, PAGE_SIZE).unwrap();
        let mut reader = Core::new(memory.view(), jit);
        if reader.jit.as_ref().is_some_and(|jit| !jit.enabled()) {
            return;
        }
        let old = memory.translate(VIRTUAL, false).unwrap();
        assert_eq!(reader.reserve(VIRTUAL), 0);
        memory.unmap(VIRTUAL, PAGE_SIZE);
        memory.map(OTHER, PAGE_SIZE).unwrap();
        memory.map(VIRTUAL, PAGE_SIZE).unwrap();
        assert_eq!(memory.translate(OTHER, false).unwrap(), old);
        assert_ne!(memory.translate(VIRTUAL, false).unwrap(), old);
        assert!(!reader.conditional(VIRTUAL, 7), "wide={wide} jit={jit}");
        assert_eq!(memory.read_u64(VIRTUAL).unwrap(), 0);
        assert_eq!(memory.read_u64(OTHER).unwrap(), 0);
    }
}

#[test]
fn remapping_invalidates_an_interpreter_reservation() {
    check_remapped_reservation(false);
}

#[test]
fn remapping_invalidates_a_jit_reservation() {
    check_remapped_reservation(true);
}

#[test]
fn assigning_a_physical_range_invalidates_reservations_from_its_free_interval() {
    let mut memory = GuestMemory::new();
    let frame = window_to_physical(DATA);
    let allocate = |memory: &mut GuestMemory| {
        assert_eq!(
            memory.allocate_physical_range(PAGE_SIZE, PAGE_SIZE, frame, frame + PAGE_SIZE),
            Some(frame)
        );
    };
    allocate(&mut memory);
    let old = memory.load_reserved(DATA, 4).unwrap();
    memory.free_physical_range(frame, PAGE_SIZE);
    assert!(!memory.store_conditional(DATA, 4, old, 7).unwrap());

    // All three physical aliases stay accessible while the frame is free.
    let alias = physical_to_window(frame, PHYSICAL_4K_BASE);
    let between = memory.load_reserved(alias, 4).unwrap();
    allocate(&mut memory);
    assert!(!memory.store_conditional(alias, 4, between, 7).unwrap());
    assert_eq!(memory.read_u32(DATA), Ok(0));
}

#[test]
fn a_virtual_mapping_invalidates_an_existing_physical_alias_reservation() {
    let mut memory = GuestMemory::new();
    memory.map(VIRTUAL, PAGE_SIZE).unwrap();
    let frame = memory.translate(VIRTUAL, false).unwrap() as u32;
    memory.unmap(VIRTUAL, PAGE_SIZE);
    let alias = physical_to_window(frame, PHYSICAL_16M_BASE);
    let between = memory.load_reserved(alias, 8).unwrap();
    memory.map(OTHER, PAGE_SIZE).unwrap();
    assert_eq!(memory.translate(OTHER, false), Ok(frame as usize));
    assert!(!memory.store_conditional(alias, 8, between, 7).unwrap());
    assert_eq!(memory.read_u64(OTHER), Ok(0));
}

#[test]
fn no_op_mapping_calls_allow_a_conditional_store_to_progress() {
    let mut memory = GuestMemory::new();
    memory.map(VIRTUAL, PAGE_SIZE).unwrap();
    let mut mapper = memory.view();
    expect_progress(&mut memory, || {
        mapper.map(VIRTUAL, PAGE_SIZE).unwrap();
        mapper.unmap(OTHER, PAGE_SIZE);
        mapper.free_physical_range(0, 0);
    });
}

#[test]
fn generation_based_conditionals_preserve_the_xma_register_fallback() {
    let mut memory = GuestMemory::new();
    if memory.tracks_reservations() {
        return;
    }
    assert!((0..RETRIES).any(|_| {
        let token = memory.load_reserved(XMA_REGISTERS_BASE, 4).unwrap();
        memory
            .store_conditional(XMA_REGISTERS_BASE, 4, token, 7)
            .unwrap()
    }));
    assert_eq!(memory.read_u32(XMA_REGISTERS_BASE), Ok(7));
}

fn reuse_frame_during_readback(remap: bool) -> GuestMemory {
    let mut memory = GuestMemory::with_tracked_reservations();
    memory.map(VIRTUAL, PAGE_SIZE).unwrap();
    recycle_on_readback(&mut memory, remap);
    memory
}

fn recycle_on_readback(memory: &mut GuestMemory, remap: bool) {
    use frey_gpu::{
        command_processor::CommandProcessor,
        renderer::{Draw, Renderer},
    };
    use std::sync::{Arc, Mutex};

    struct Recycle {
        memory: GuestMemory,
        remap: bool,
    }
    impl Renderer for Recycle {
        fn draw(&mut self, _: &mut dyn GpuBus, _: &Draw) -> Result<(), String> {
            unreachable!()
        }

        fn materialize_gpu_read(&mut self, _: &mut dyn GpuBus, physical: u32) {
            // Reuse the frame while the original access is waiting for the GPU.
            self.memory.unmap(VIRTUAL, PAGE_SIZE);
            self.memory.map(OTHER, PAGE_SIZE).unwrap();
            assert_eq!(
                self.memory.translate(OTHER, false).unwrap(),
                physical as usize
            );
            self.memory.write_u32(OTHER, 42).unwrap();
            if self.remap {
                self.memory.map(VIRTUAL, PAGE_SIZE).unwrap();
                self.memory.write_u32(VIRTUAL, 11).unwrap();
            }
        }
    }

    let physical = memory.translate(VIRTUAL, false).unwrap() as u32;
    let mut processor = CommandProcessor::default();
    processor.renderer = Some(Box::new(Recycle {
        memory: memory.view(),
        remap,
    }));
    memory.attach_gpu_readback(Arc::new(Mutex::new(processor)));
    memory.protect_gpu_read(physical, PAGE_SIZE);
}

#[test]
fn remapping_during_gpu_readback_invalidates_a_conditional_store() {
    let mut memory = GuestMemory::new();
    memory.map(VIRTUAL, PAGE_SIZE).unwrap();
    memory.write_u32(VIRTUAL, 11).unwrap();
    let token = memory.load_reserved(VIRTUAL, 4).unwrap();
    recycle_on_readback(&mut memory, true);
    assert!(!memory.store_conditional(VIRTUAL, 4, token, 7).unwrap());
    assert_eq!(memory.read_u32(VIRTUAL), Ok(11));
    assert_eq!(memory.read_u32(OTHER), Ok(42));
}

#[test]
fn a_reserved_load_rechecks_its_mapping_after_gpu_readback() {
    let mut memory = reuse_frame_during_readback(false);
    assert_eq!(
        memory.load_reserved(VIRTUAL, 4),
        Err(LoadError::Fault(MemoryFault {
            address: VIRTUAL,
            write: false,
        }))
    );
    assert_eq!(memory.read_u32(OTHER).unwrap(), 42);
    assert!(memory.with_direct_ram_words(OTHER, 1, |_| ()).is_some());
}

#[test]
fn ordinary_accesses_recheck_their_mapping_after_gpu_readback() {
    let mut memory = reuse_frame_during_readback(false);
    assert_eq!(
        memory.read_u32(VIRTUAL),
        Err(MemoryFault {
            address: VIRTUAL,
            write: false
        })
    );
    let fault = MemoryFault {
        address: VIRTUAL,
        write: true,
    };
    let mut memory = reuse_frame_during_readback(false);
    assert_eq!(memory.write_u32(VIRTUAL, 7), Err(fault));
    assert_eq!(memory.read_u32(OTHER), Ok(42));
    let mut memory = reuse_frame_during_readback(false);
    assert_eq!(memory.write(VIRTUAL, &[7]), Err(fault));
    assert_eq!(memory.read_u32(OTHER), Ok(42));
}

#[test]
fn compare_exchange_cannot_write_a_recycled_frame_after_gpu_readback() {
    let mut memory = reuse_frame_during_readback(false);
    let result = memory.compare_exchange(VIRTUAL, 4, 42, 7);
    assert_eq!(memory.read_u32(OTHER), Ok(42));
    assert_eq!(
        result,
        Err(MemoryFault {
            address: VIRTUAL,
            write: true
        })
    );
}

#[test]
fn an_access_follows_the_replacement_mapping_after_gpu_readback() {
    let mut memory = reuse_frame_during_readback(true);
    assert_eq!(memory.read_u32(VIRTUAL), Ok(11));
    assert_eq!(memory.read_u32(OTHER), Ok(42));
    let mut memory = reuse_frame_during_readback(true);
    assert_eq!(memory.compare_exchange(VIRTUAL, 4, 11, 7), Ok(true));
    assert_eq!(memory.read_u32(VIRTUAL), Ok(7));
    assert_eq!(memory.read_u32(OTHER), Ok(42));
}

#[test]
fn a_split_store_checks_both_pages_before_writing_after_gpu_readback() {
    let mut memory = reuse_frame_during_readback(false);
    memory.map(VIRTUAL - PAGE_SIZE, PAGE_SIZE).unwrap();
    assert_eq!(
        memory.write_u32(VIRTUAL - 2, u32::MAX),
        Err(MemoryFault {
            address: VIRTUAL,
            write: true
        })
    );
    assert_eq!(memory.read_u16(VIRTUAL - 2), Ok(0));
    assert_eq!(memory.read_u32(OTHER), Ok(42));
}

#[test]
fn a_paged_run_predating_the_store_trap_prevents_a_valid_reservation() {
    let mut memory = GuestMemory::with_tracked_reservations();
    let mut writer = memory.view();
    let epoch = writer.paged_execution().unwrap();
    memory.write_u32(DATA, 7).unwrap();
    epoch.sequence.store(1, Ordering::SeqCst);
    let early = memory.load_reserved(DATA, 4).unwrap();
    assert_eq!((early.value, early.size), (7, 0));
    // A newer run may already be active, but it must have seen the trap.
    epoch.sequence.store(3, Ordering::SeqCst);
    assert!(!memory.store_conditional(DATA, 4, early, 8).unwrap());
    expect_progress(&mut memory, || {});
}

#[test]
fn new_granules_drain_writers_even_when_the_page_was_already_trapped() {
    let mut first = GuestMemory::with_tracked_reservations();
    let mut second = first.view();
    let a = first.paged_execution().unwrap();
    let b = second.paged_execution().unwrap();
    // The first worker may have passed the check on the second granule.
    // Both workers are still in generated code when the second bit is set.
    for (page, finishing, remaining) in [(DATA, &a, &b), (DATA + PAGE_SIZE, &b, &a)] {
        let other = page + RESERVATION_GRANULE;
        a.sequence.fetch_add(1, Ordering::SeqCst);
        b.sequence.fetch_add(1, Ordering::SeqCst);
        assert_eq!(first.load_reserved(page, 4).unwrap().size, 0);
        assert_eq!(second.load_reserved(other, 4).unwrap().size, 0);
        // Completing either run alone must not release the other one's stores.
        finishing.sequence.fetch_add(1, Ordering::SeqCst);
        assert_eq!(second.load_reserved(other, 4).unwrap().size, 0);
        assert_eq!(first.load_reserved(page, 4).unwrap().size, 0);
        remaining.sequence.fetch_add(1, Ordering::SeqCst);
        assert_eq!(second.load_reserved(other, 4).unwrap().size, 4);
    }
    a.sequence.fetch_add(1, Ordering::SeqCst);
    assert_eq!(second.load_reserved(DATA, 4).unwrap().size, 4);
    let last = DATA + PAGE_SIZE - 4;
    assert_eq!(second.load_reserved(last, 4).unwrap().size, 0);
    a.sequence.fetch_add(1, Ordering::SeqCst);
    assert_eq!(second.load_reserved(last, 4).unwrap().size, 4);
}

#[test]
fn worker_slices_reuse_the_registration_only_for_the_same_memory() {
    let memory = GuestMemory::with_tracked_reservations();
    let mut slot = super::WorkerReservations::default();
    let register = |slot: &mut super::WorkerReservations, memory: &GuestMemory| {
        let mut worker = memory.worker_view();
        slot.bind(&mut worker);
        worker.paged_execution().unwrap()
    };
    if !memory.pages_state.fastmem_base().is_null() {
        return;
    }
    let initial = register(&mut slot, &memory);
    assert!(std::sync::Arc::ptr_eq(
        &initial,
        &register(&mut slot, &memory)
    ));
    let other = GuestMemory::with_tracked_reservations();
    assert!(!std::sync::Arc::ptr_eq(
        &initial,
        &register(&mut slot, &other)
    ));
}

#[test]
fn a_dma_pin_cannot_overtake_a_private_store() {
    use frey_gpu::bus::RamId;
    let id = RamId::default();
    let mut pages = super::PageState::default();
    pages
        .reservations
        .get_or_insert_with(super::reservations::Reservations::new);
    pages.enable_dma_reads(id.clone());
    let mut memory = GuestMemory::with_pages(pages);
    let gpu = memory.gpu_view();
    let view = memory.paged_execution().unwrap();
    let reservation = memory.load_reserved(DATA, 4).unwrap();
    memory.write_u32(DATA, 7).unwrap();

    // A store in this run may see the open bit just before the pin.
    view.sequence.store(1, Ordering::SeqCst);
    assert!(gpu.try_dma_read(&id, reservation.physical, 4).is_none());
    assert!(gpu.try_dma_read(&id, reservation.physical, 4).is_none());
    view.sequence.store(3, Ordering::SeqCst);
    assert!(gpu.try_dma_read(&id, reservation.physical, 4).is_some());
}

#[test]
fn a_second_worker_must_drain_the_first_workers_direct_stores() {
    let mut a = GuestMemory::with_tracked_reservations();
    let mut b = a.view();
    let run = a.paged_execution().unwrap();
    b.paged_execution().unwrap();
    let alias = physical_to_window(window_to_physical(DATA), PHYSICAL_16M_BASE);
    a.write_u32(DATA, 7).unwrap();
    let old = a.load_reserved(DATA, 4).unwrap();
    assert_eq!(old.size, 4);
    a.write_u32(alias, 7).unwrap();
    assert!(!a.store_conditional(DATA, 4, old, 8).unwrap());

    // A may have passed its store check before B reserved the same word.
    run.sequence.store(1, Ordering::SeqCst);
    let early = b.load_reserved(alias, 4).unwrap();
    assert_eq!((early.value, early.size), (7, 0));
    assert_eq!(b.load_reserved(DATA, 4).unwrap().size, 0);
    // A's next run sees the restored check. Only the old run had to drain.
    run.sequence.store(3, Ordering::SeqCst);
    assert!(!b.store_conditional(DATA, 4, early, 8).unwrap());
    expect_progress(&mut b, || {});
}

#[test]
fn paged_jit_direct_stores_are_private_until_the_granule_is_shared() {
    let mut a = Core::new(program(false), true);
    if !a.jit.as_ref().unwrap().enabled() || !a.memory.fast_tables().unwrap().fastmem.is_null() {
        return;
    }
    a.memory.map(VIRTUAL, PAGE_SIZE).unwrap();
    let physical = a.memory.translate(VIRTUAL, false).unwrap() as u32;
    let alias = physical_to_window(physical, PHYSICAL_16M_BASE);
    let mut b = Core::new(a.memory.view(), true);
    let store = |core: &mut Core, address, value| {
        core.state.gpr[4] = u64::from(address);
        core.state.gpr[6] = value;
        core.run(STORE).slow_writes
    };
    // Register both workers and warm the store block before A's first LR.
    assert_eq!(store(&mut b, VIRTUAL, 7), 0);
    assert_eq!(store(&mut a, VIRTUAL, 7), 0);
    let old = a.memory.load_reserved(VIRTUAL, 4).unwrap();
    assert_eq!(store(&mut a, alias, 7), 1);
    assert!(!a.memory.store_conditional(VIRTUAL, 4, old, 8).unwrap());
    assert_eq!(store(&mut a, alias, 8), 0);
    assert_eq!(b.memory.read_u32(VIRTUAL).unwrap(), 8);

    // A fresh LR by the same executor must restore its own store check.
    let again = a.memory.load_reserved(VIRTUAL, 4).unwrap();
    assert_eq!(again.size, 4);
    assert_eq!(store(&mut a, alias, 8), 1);
    assert!(!a.memory.store_conditional(VIRTUAL, 4, again, 9).unwrap());
    assert_eq!(store(&mut a, VIRTUAL, 8), 0);
    assert_eq!(store(&mut b, alias, 8), 1);
    let mut late = Core::new(a.memory.view(), true);
    assert_eq!(store(&mut late, VIRTUAL, 8), 1);
    assert_eq!(store(&mut a, VIRTUAL, 8), 0);

    // A same-value store now has to invalidate B's reservation through either alias.
    let shared = b.memory.load_reserved(alias, 4).unwrap();
    assert_eq!(shared.size, 4);
    assert_eq!(store(&mut a, VIRTUAL, 8), 1);
    assert!(!b.memory.store_conditional(alias, 4, shared, 9).unwrap());
    a.memory.load_reserved(VIRTUAL, 4).unwrap();
    assert_eq!(store(&mut a, alias, 8), 1);
    assert_eq!(store(&mut a, VIRTUAL, 8), 1);
    assert_eq!(store(&mut b, alias, 8), 1);

    // Reusing the frame lets B become its first reserving worker.
    a.memory.unmap(VIRTUAL, PAGE_SIZE);
    a.memory.map(VIRTUAL, PAGE_SIZE).unwrap();
    assert_eq!(a.memory.translate(VIRTUAL, false).unwrap() as u32, physical);
    b.memory.load_reserved(VIRTUAL, 4).unwrap();
    assert_eq!(store(&mut b, alias, 0), 1);
    assert_eq!(store(&mut b, VIRTUAL, 0), 0);
    assert_eq!(store(&mut a, alias, 0), 1);
}

#[test]
fn paged_jit_only_skips_the_handler_outside_reserved_granules() {
    use frey_gpu::bus::{DmaSource, RamId};
    use std::sync::Arc;

    let id = RamId::default();
    let mut pages = super::PageState::default();
    pages
        .reservations
        .get_or_insert_with(super::reservations::Reservations::new);
    pages.enable_dma_reads(id.clone());
    let mut memory = GuestMemory::with_pages(pages);
    memory.write_u32(STORE, 0x90C4_0000).unwrap(); // stw r6,0(r4)
    memory.write_u32(STORE + 4, 0x4800_0000).unwrap();
    let mut writer = Core::new(memory.view(), true);
    if !writer.jit.as_ref().unwrap().enabled() {
        return;
    }
    let store = |writer: &mut Core, address| {
        writer.state.gpr[4] = u64::from(address);
        writer.run(STORE).slow_writes
    };
    let neighbor = DATA + RESERVATION_GRANULE;
    let last = DATA + PAGE_SIZE - 4;
    // Warm the very same block before any store traps are installed.
    assert_eq!(store(&mut writer, last), 0);
    let reserved = memory.load_reserved(neighbor, 4).unwrap();
    assert_eq!(store(&mut writer, DATA), 0);
    assert_eq!(store(&mut writer, last), 0);
    assert_eq!(store(&mut writer, neighbor - 4), 0);
    // The first byte lies in the clear granule, but the last three do not.
    assert_eq!(store(&mut writer, neighbor - 1), 1);
    assert_ne!(
        memory.load_reserved(neighbor, 4).unwrap().version,
        reserved.version
    );
    memory.load_reserved(last, 4).unwrap();
    assert_eq!(store(&mut writer, last), 1);
    assert_eq!(store(&mut writer, neighbor), 1);

    // An independent write watch still covers every granule.
    let mut gpu = memory.gpu_view();
    let physical = memory.translate(DATA, false).unwrap();
    gpu.watch(physical as u32, 4);
    assert_eq!(store(&mut writer, DATA), 1);
    assert!(gpu.take_dirty(physical as u32, 4));
    let pending = gpu.try_dma_read(&id, physical as u32, 4).unwrap();
    assert_eq!(store(&mut writer, DATA), 1);
    assert!(matches!(
        pending.commit(Arc::new(|| panic!("expected a snapshot"))),
        DmaSource::Snapshot(_)
    ));
    assert_eq!(store(&mut writer, DATA), 0);
    memory
        .pages_state
        .reservations
        .as_ref()
        .unwrap()
        .watch_whole_page(physical >> PAGE_SHIFT);
    assert_eq!(store(&mut writer, DATA), 1);
}

#[test]
fn paged_bulk_stores_check_the_aligned_granule() {
    let mut memory = program(false);
    let mut writer = Core::new(memory.view(), true);
    if !writer.jit.as_ref().unwrap().enabled() || !memory.fast_tables().unwrap().fastmem.is_null() {
        return;
    }
    let reserved = DATA + RESERVATION_GRANULE;
    for (i, word) in [
        0x7C00_27EC, // dcbz 0,r4
        0x7C20_27EC, // dcbz128 0,r4
        0x7C20_21CE, // stvx v1,0,r4
        0x7C20_250E, // stvlx v1,0,r4
        0x7C20_254E, // stvrx v1,0,r4
    ]
    .into_iter()
    .enumerate()
    {
        let pc = STORE + 64 + i as u32 * 8;
        memory.write_u32(pc, word).unwrap();
        memory.write_u32(pc + 4, 0x4800_0000).unwrap();
        let before = memory.load_reserved(reserved, 4).unwrap().version;
        for (address, slow) in [(reserved - 1, 0), (reserved + RESERVATION_GRANULE - 1, 1)] {
            writer.state.gpr[4] = u64::from(address);
            assert_eq!(writer.run(pc).fallbacks, slow, "{word:08x} {address:08x}");
            let after = memory.load_reserved(reserved, 4).unwrap().version;
            assert_eq!(after != before, slow != 0, "{word:08x} {address:08x}");
        }
    }
}

#[test]
fn gpu_handoff_keeps_track_of_an_in_flight_private_store() {
    let mut writer = GuestMemory::with_tracked_reservations();
    let mut reader = writer.view();
    let mut gpu = writer.gpu_view();
    let view = writer.paged_execution().unwrap();
    let reservation = writer.load_reserved(DATA, 4).unwrap();
    writer.write_u32(DATA, 7).unwrap();

    view.sequence.store(1, Ordering::SeqCst);
    gpu.protect_gpu_read(reservation.physical, 4);
    assert!(!gpu.can_store_resolve(reservation.physical, 4));
    gpu.unprotect_gpu_read(reservation.physical, 4);
    // The GPU has finished, but an earlier CPU store can still be in flight.
    assert_eq!(reader.load_reserved(DATA, 4).unwrap().size, 0);
    view.sequence.store(3, Ordering::SeqCst);
    expect_progress(&mut reader, || {});
    gpu.protect_gpu_read(reservation.physical, 4);
    assert!(gpu.can_store_resolve(reservation.physical, 4));
    gpu.unprotect_gpu_read(reservation.physical, 4);
}

#[test]
fn gpu_ownership_cancels_the_reservation_and_defers_the_next_load() {
    let mut memory = GuestMemory::with_tracked_reservations();
    let mut gpu = memory.gpu_view();
    memory.defer_loads = true;
    let old = memory.load_reserved(DATA, 4).unwrap();
    gpu.protect_gpu_read(old.physical, 4);
    assert_eq!(
        memory.load_reserved(DATA, 4),
        Err(LoadError::Pending(old.physical >> PAGE_SHIFT))
    );
    gpu.unprotect_gpu_read(old.physical, 4);
    assert!(!memory.store_conditional(DATA, 4, old, 9).unwrap());
    expect_progress(&mut memory, || {});
}

#[test]
fn stores_to_a_different_granule_on_the_same_page_allow_progress() {
    let mut memory = GuestMemory::with_tracked_reservations();
    let mut writer = memory.view();
    let old = memory.load_reserved(DATA, 4).unwrap();
    writer.write_u32(DATA + 4, 0).unwrap();
    assert!(!memory.store_conditional(DATA, 4, old, 9).unwrap());
    // The current model tracks 128-byte granules.
    expect_progress(&mut memory, || writer.write_u32(DATA + 128, 0).unwrap());
}

#[test]
fn bulk_stores_invalidate_reservations_on_both_sides_of_a_page_boundary() {
    let mut memory = GuestMemory::with_tracked_reservations();
    let mut writer = memory.view();
    let mut gpu = memory.gpu_view();
    let right = DATA + PAGE_SIZE;
    let left = right - 4;
    for by_gpu in [false, true] {
        let a = memory.load_reserved(left, 4).unwrap();
        let b = memory.load_reserved(right, 4).unwrap();
        if by_gpu {
            gpu.write_bytes(a.physical, &[0; 8]);
        } else {
            writer.write_bytes(left, &[0; 8]).unwrap();
        }
        assert!(!memory.store_conditional(left, 4, a, 1).unwrap());
        assert!(!memory.store_conditional(right, 4, b, 1).unwrap());
    }
}
