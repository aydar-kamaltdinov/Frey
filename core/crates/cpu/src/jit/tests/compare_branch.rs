// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! PowerPC compare followed by a conditional side exit.

use super::*;

#[test]
fn branch_at_loop_head_reads_the_comparison_from_the_back_edge() {
    let _engines = crate::test_engines::shared();
    let mut jit = Jit::<Linear>::new();
    if !jit.enabled() {
        return;
    }
    let mut memory = Linear::new();
    let program = [
        d_form(11, 0, 3, 0), // cmpwi r3,0
        0x4182_000C,         // beq done
        d_form(11, 0, 3, 1), // cmpwi r3,1
        0x4182_FFF8,         // beq back to the first beq
        SC,
    ];
    for (i, word) in program.into_iter().enumerate() {
        memory.write_u32(CODE + 4 * i as u32, word).unwrap();
    }
    let mut state = ThreadState {
        pc: CODE,
        ..Default::default()
    };
    state.gpr[3] = 1;
    let mut expected = state.clone();
    let result = Interpreter::new().run(&mut expected, &mut memory, 8);
    assert_eq!(jit.run(&mut state, &mut memory, 8), result);
    assert_states_match("bc at loop head", &state, &expected);
}

#[test]
fn both_edges_preserve_cr_so_and_retirement() {
    let _engines = crate::test_engines::shared();
    let mut jit = Jit::<Linear>::new();
    if !jit.enabled() {
        return;
    }
    let mut interpreter = Interpreter::new();
    let mut memory = Linear::new();
    let mut programs = Vec::new();
    let mut pc = CODE;
    for (field, wide) in [(0, 0), (6, 1), (7, 0)] {
        let destination = (field << 2) | wide;
        for cmp in [
            d_form(11, destination, 3, 0),
            d_form(11, destination, 3, 0x8000),
            d_form(10, destination, 3, 0),
            d_form(10, destination, 3, 1),
            x_form(destination, 3, 5, 0, false),
            x_form(destination, 3, 5, 32, false),
        ] {
            for bit in 0..4 {
                for bo in [4, 12] {
                    let bc = d_form(16, bo, field * 4 + bit, 8);
                    programs.push((pc, cmp, bc));
                    for word in [
                        d_form(14, 9, 3, 1), // dirty r9 at the side exit
                        cmp,
                        bc,
                        d_form(14, 11, 0, 1),
                        x_form(4, 0, 0, 19, false), // mfcr r4
                        SC,
                    ] {
                        memory.write_u32(pc, word).unwrap();
                        pc += 4;
                    }
                }
            }
        }
    }
    assert!(pc <= CODE + PAGE);
    for (pc, cmp, bc) in programs {
        for (a, b) in [
            (0, 0),
            (1, 0),
            (1 << 32, 0),
            (u64::MAX, 1),
            (1 << 63, i64::MAX as u64),
            (0x7fff_ffff, 0x8000_0000),
        ] {
            for so in [false, true] {
                let mut initial = ThreadState {
                    pc,
                    cr: 0xA5A5_5A5A,
                    ..Default::default()
                };
                initial.xer.so = so;
                initial.gpr[3] = a;
                initial.gpr[5] = b;
                let mut expected = initial.clone();
                let result = interpreter.run(&mut expected, &mut memory, 6);
                let mut actual = initial.clone();
                let case = format!("{cmp:08X} {bc:08X} a={a:x} b={b:x} so={so}");
                assert_eq!(jit.run(&mut actual, &mut memory, 6), result, "{case}");
                assert_states_match(&case, &actual, &expected);
                if result.0 == 5 {
                    // This edge is now linked. Expiring at the branch must
                    // expose the comparison before running the target.
                    let mut expected = initial.clone();
                    let result = interpreter.run(&mut expected, &mut memory, 3);
                    assert_eq!(jit.run(&mut initial, &mut memory, 3), result, "{case}");
                    assert_states_match(&case, &initial, &expected);
                }
            }
        }
    }
}

/// Repeated conditional exits, including the cost of the linked target.
#[test]
#[ignore = "local comparison and branch microbenchmark"]
fn benchmark_compare_branch() {
    use std::time::Instant;
    const SITES: u64 = 12;
    const PASSES: u64 = 100_000;
    let _engines = crate::test_engines::shared();
    for (name, cmp, branch) in [
        ("cmpwi beq", d_form(11, 0, 3, 0), 0x4182_0008),
        ("cmpwi blt", d_form(11, 0, 3, 1), 0x4180_0008),
        ("cmplwi beq", d_form(10, 0, 3, 0), 0x4182_0008),
    ] {
        let mut jit = Jit::<Linear>::new();
        if !jit.enabled() {
            return;
        }
        let mut memory = Linear::new();
        let mut pc = CODE;
        for _ in 0..SITES {
            for word in [cmp, branch, 0x396B_0001] {
                // addi r11,r11,1
                memory.write_u32(pc, word).unwrap();
                pc += 4;
            }
        }
        memory
            .write_u32(pc, 0x4800_0000 | (CODE.wrapping_sub(pc) & 0x03FF_FFFC))
            .unwrap();
        for taken in [false, true] {
            let mut state = ThreadState {
                pc: CODE,
                ..Default::default()
            };
            state.gpr[3] = u64::from(!taken);
            let steps = SITES * (3 - u64::from(taken)) + 1;
            assert_eq!(
                jit.run(&mut state, &mut memory, steps * 10),
                (steps * 10, None)
            );
            let mut samples = [0.0; 9];
            for time in &mut samples {
                let begin = Instant::now();
                let result = jit.run(&mut state, &mut memory, steps * PASSES);
                *time = begin.elapsed().as_nanos() as f64 / (SITES * PASSES) as f64;
                assert_eq!(result, (steps * PASSES, None));
                assert_eq!(state.pc, CODE);
            }
            samples.sort_by(f64::total_cmp);
            eprintln!(
                "{name} taken={taken} median ns/site={:.3} code={} B",
                samples[4],
                jit.statistics().code_bytes
            );
        }
    }
}
