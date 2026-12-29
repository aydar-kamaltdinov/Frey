// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Synthetic PowerPC loops. Compare a complete observed turn to an interpreter turn.
use super::*;
use crate::loader::BLR;
use crate::system::audit_deep::import_test_system;
use frey_cpu::state::YIELD_HINT;
use frey_gpu::bus::GpuBus;

fn check_loop(code: &[u32], entry_offset: u32, expected_hints: usize) {
    const FENCE: u32 = 0x3000;
    let (mut system, mut s) = import_test_system();
    let block = system.kernel.scheduler.threads[0].block;
    system.memory.map(s.pc, 4096).unwrap();
    for (i, &word) in code.iter().enumerate() {
        system.memory.write_u32(s.pc + 4 * i as u32, word).unwrap();
    }
    let mut gpu = system.memory.gpu_view();
    gpu.write_fence(FENCE, 1);
    let mut mem = system.memory.worker_view();
    assert!(passive_irql(&s, &mem).is_some());
    s.gpr[5] = u64::from(0xa000_0000 | FENCE);
    let entry = s.pc + entry_offset;

    // Let the real calls establish LR, scratch registers and stack contents.
    let mut cpu = Interpreter::default();
    let mut advance = |s: &mut ThreadState| {
        for _ in 0..iteration::MAX_STEPS {
            assert!(matches!(cpu.step(s, &mut mem), None | Some(Exit::Yield)));
            if s.pc == entry {
                return;
            }
        }
        panic!("did not reach {entry:08X}");
    };
    if s.pc != entry {
        advance(&mut s);
    }
    let before = s.retired_instructions;
    advance(&mut s);
    let steps = s.retired_instructions - before;
    let (retired, lr, regs) = (s.retired_instructions, s.lr, Registers::capture(&s));
    let slots = s.gpr[1] as u32 + 16;
    let stack = mem.read_u64(slots).unwrap();

    let mut observer = Observer::default();
    observer.reset([block.stack_limit, block.stack_base], None);
    observer.begin_continuation(&s, &mem);
    let mut hints = 0;
    while observer.observing() {
        let (_, exit) = observer.run_step(&mut s, &mut mem, |_, _, _, _| unreachable!());
        match exit {
            Some(Exit::Yield) => hints += 1,
            None | Some(Exit::CallHandled { .. }) => {}
            other => panic!("unexpected exit: {other:?}"),
        }
        assert!(s.retired_instructions - retired <= steps);
        assert!(observer.pending.is_none() || s.pc == entry);
    }
    assert_eq!(hints, expected_hints);
    assert_eq!(s.retired_instructions - retired, steps);
    assert_eq!((s.pc, s.lr), (entry, lr));
    assert!(regs.matches(&s));
    assert_eq!(mem.read_u64(slots).unwrap(), stack);
    let wait = observer.pending.expect("stable loop around a GPU fence");
    assert!(matches!(wait.inputs.source, PollSource::Fence(_)));
    let fast = FastCalls::new(&system);
    assert!(wait.valid(&mem, &fast));
    gpu.write_fence(FENCE, 2);
    assert!(!wait.valid(&mem, &fast));
}

#[test]
fn nested_call_counts_hints_on_the_stack_before_reading_the_fence() {
    let code = [
        0x3885_0000, // addi r4,r5,0
        0x4800_0011, // bl outer
        0x2c03_0001, // cmpwi r3,1
        0x4182_fff4, // beq entry
        0x6000_0000, // done
        0x7d08_02a6, // outer: mflr r8
        0x4800_000d, // bl inner
        0x7d08_03a6, // mtlr r8
        BLR,
        0x38c0_0003, // inner: li r6,3
        0x90c1_0010, // stw r6,16(r1)
        YIELD_HINT,
        0x80c1_0010, // lwz r6,16(r1)
        0x38c6_ffff, // addi r6,r6,-1
        0x90c1_0010, // stw r6,16(r1)
        0x2c06_0000, // cmpwi r6,0
        0x4082_ffec, // bne hint
        0x8064_0000, // lwz r3,0(r4)
        BLR,
    ];
    check_loop(&code, 0, 3);
}

#[test]
fn resume_after_bl_rechecks_busy_with_the_same_saved_result_and_link() {
    let code = [
        0x4800_0011, // bl busy
        0x2c03_0000, // entry: cmpwi r3,0
        0x4082_fff8, // bne back to bl
        0x6000_0000, // done
        0x7d08_02a6, // busy: mflr r8
        0x9101_0014, // stw r8,20(r1)
        0x8065_0000, // lwz r3,0(r5)
        0x7063_0001, // andi. r3,r3,1
        0x9061_0010, // stw r3,16(r1)
        BLR,
    ];
    check_loop(&code, 4, 0);
}

#[test]
fn resume_inside_callee_checks_the_callers_retry_and_the_gpu_fence() {
    // A quantum can repeatedly end inside the callee, never at the call or comparison.
    for compare in [0x2f03_0001, 0x2b03_0001] {
        let code = [
            0x4800_0011, // bl read
            compare,     // cmpwi or cmplwi cr6,r3,1
            0x419a_fff8, // beq cr6,back to bl
            0x6000_0000, // done
            0x8065_0000, // read: lwz r3,0(r5)
            0x9061_0010, // entry: stw r3,16(r1)
            BLR,
        ];
        check_loop(&code, 20, 0);
    }
}

#[test]
fn a_repeated_call_cannot_hide_a_write_or_invent_a_gpu_publication() {
    // At return, even a store that leaves the registers unchanged
    // disqualifies the wait if it escaped the stack or changed a local.
    for (store, publish) in [
        (0x9064_0000, true),  // stw r3,0(r4), same value in shared RAM
        (0x9061_0010, true),  // stw r3,16(r1), changed stack value
        (0x6000_0000, false), // nop, ordinary memory without a GPU producer
    ] {
        let (mut system, mut s) = import_test_system();
        let block = system.kernel.scheduler.threads[0].block;
        let pc = s.pc;
        let code = [
            0x4800_0009, // bl read
            0x4bff_fffc, // b entry
            0x8065_0000, // read: lwz r3,0(r5)
            store,
            BLR,
        ];
        system.memory.map(pc, 4096).unwrap();
        for (i, word) in code.iter().enumerate() {
            system.memory.write_u32(pc + i as u32 * 4, *word).unwrap();
        }
        s.lr = (pc + 4).into();
        s.gpr[3] = 1;
        s.gpr[4] = 0xa000_5000;
        s.gpr[5] = 0xa000_3000;
        system.memory.write_u32(s.gpr[4] as u32, 1).unwrap();
        system.memory.write_u32(s.gpr[1] as u32 + 16, 0).unwrap();
        if publish {
            system.memory.gpu_view().write_fence(0x3000, 1);
        } else {
            system.memory.write_u32(s.gpr[5] as u32, 1).unwrap();
        }
        let mut mem = system.memory.worker_view();
        let mut observer = Observer::default();
        observer.reset([block.stack_limit, block.stack_base], None);
        observer.begin_continuation(&s, &mem);
        assert!(observer.observing());
        while observer.observing() {
            let exit = observer.step(&mut s, &mut mem);
            assert!(
                exit.is_none() || (!publish && exit == Some(Exit::CallHandled { poll: false }))
            );
        }
        if !publish {
            let wait = observer.pending.expect("ordinary RAM is a real input");
            assert!(matches!(wait.inputs.source, PollSource::Ram));
            let fast = FastCalls::new(&system);
            assert!(wait.valid(&mem, &fast));
            mem.write_u32(s.gpr[5] as u32, 2).unwrap();
            assert!(!wait.valid(&mem, &fast));
        } else {
            assert!(observer.pending.is_none());
        }
        if store == 0x9061_0010 {
            assert_eq!(mem.read_u32(s.gpr[1] as u32 + 16).unwrap(), 1);
        }
    }
}

#[test]
fn restored_stack_needs_a_real_external_read_and_rechecks_it() {
    // No calls, no prescribed branch shape. The same instructions run
    // with an external input, a stack-only input, and a racing writer.
    for (local, race) in [(false, false), (true, false), (false, true)] {
        let (mut system, mut s) = import_test_system();
        let block = system.kernel.scheduler.threads[0].block;
        let pc = s.pc;
        let stack = s.gpr[1] as u32;
        let input = if local { stack + 24 } else { 0xa000_5000 };
        system.memory.map(pc, 4096).unwrap();
        for (i, word) in [
            0x8065_0000, // lwz r3,0(r5)
            0x9081_0010, // stw r4,16(r1)
            0x9061_0010, // stw r3,16(r1)
            0x4bff_fff4, // b entry
        ]
        .into_iter()
        .enumerate()
        {
            system.memory.write_u32(pc + i as u32 * 4, word).unwrap();
        }
        system.memory.write_u32(input, 1).unwrap();
        system.memory.write_u32(stack + 16, 1).unwrap();
        s.gpr[3..6].copy_from_slice(&[1, 2, input as u64]);
        let mut mem = system.memory.worker_view();
        let mut observer = Observer::default();
        observer.reset([block.stack_limit, block.stack_base], None);
        observer.begin_continuation(&s, &mem);
        assert!(observer.step(&mut s, &mut mem).is_none());
        if race {
            system.memory.write_u32(input, 2).unwrap();
        }
        while observer.observing() {
            let _ = observer.step(&mut s, &mut mem);
        }
        assert_eq!(s.pc, pc);
        assert_eq!(mem.read_u32(stack + 16).unwrap(), 1);
        assert_eq!(observer.pending.is_some(), !local && !race);
        if let Some(wait) = observer.pending {
            assert!(matches!(wait.inputs.source, PollSource::Ram));
            let fast = FastCalls::new(&system);
            assert!(wait.valid(&mem, &fast));
            system.memory.write_u32(input, 2).unwrap();
            assert!(!wait.valid(&mem, &fast));
        }
    }
}
