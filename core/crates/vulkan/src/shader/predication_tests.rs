// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use super::*;

#[test]
fn predicated_loop_writes_read_the_previous_value_once() {
    let mut b = Builder::new(Stage::Pixel, 0, &ControlConstants::default());
    b.enter_loop();
    b.active = Some(b.m.bool_constant(true));
    let value = b.vconst([1.0; 4]);
    b.write(7, 0b1010, false, value).unwrap();
    let loads: Vec<_> = b.body.iter().filter(|(op, _)| *op == op::LOAD).collect();
    assert_eq!(loads.len(), 1);
    let old = loads[0].1[1];
    assert!(b
        .body
        .iter()
        .any(|(op, words)| op == op::VECTOR_SHUFFLE && words[2] == old));
    assert!(b
        .body
        .iter()
        .any(|(op, words)| op == op::SELECT && words[4] == old));
}

#[test]
fn predicated_loop_fetch_updates_only_the_selected_lane() {
    let mut b = Builder::new(Stage::Pixel, 0, &ControlConstants::default());
    b.enter_loop();
    let condition = b.m.bool_constant(true);
    b.active = Some(condition);
    // R7.__x_ keeps the other three channels, even when predicated.
    let fetch = Fetch(Slot::from_words([7 << 12, 0o7077, 0]));
    let value = b.fconst(0.25);
    b.write_fetched(fetch, &[value]).unwrap();
    let loads: Vec<_> = b.body.iter().filter(|(op, _)| *op == op::LOAD).collect();
    assert_eq!(loads.len(), 1);
    let [ty, old, target] = *loads[0].1 else {
        unreachable!()
    };
    assert_eq!(ty, b.float);
    let register = b.m.int_constant(7);
    let channel = b.m.int_constant(2);
    assert!(b.body.iter().any(|(op, words)| {
        op == op::ACCESS_CHAIN && words[1..] == [target, b.registers, register, channel]
    }));
    let selected = b.body.iter().find(|(op, _)| *op == op::SELECT).unwrap().1;
    assert_eq!(&selected[2..], &[condition, value, old]);
    assert!(b
        .body
        .iter()
        .any(|i| i == (op::STORE, &[target, selected[1]])));
    assert_eq!(b.written_in_loop, 1 << 7);
}

#[test]
fn coissued_constant_multiply_reads_the_channel_before_the_vector_write() {
    // MAXv R0.y = max(C1.y, C1.y) and MUL_CONST_0 R4.w = C2.x * R0.y.
    let alu = Alu(Slot::from_words([
        (4 << 8) | (2 << 16) | (8 << 20) | (CONSTANT_SCALAR_FIRST << 26),
        0x41,
        (2 << 24) | (1 << 16) | (1 << 8) | 2,
    ]));
    let mut b = Builder::new(Stage::Pixel, 0, &ControlConstants::default());
    let old = b.fconst(3.0);
    b.write_channel(0, 1, old);
    b.alu_body(alu).unwrap();
    assert_ne!(b.load_register_channel(0, 1), old);
    let product = b.load_register_channel(4, 3);
    assert!(b
        .body
        .iter()
        .any(|(opcode, words)| { opcode == op::F_MUL && words[1] == product && words[3] == old }));
}

// MAXv C0, C0 and RETAIN_PREV C1.w. An export uses vector_dest for both
// results, even when the instruction's scalar_dest field is zero.
fn split_export(dest: u32, vector: u32, scalar: u32) -> Alu {
    Alu(Slot::from_words([
        dest | 1 << 15 | vector << 16 | scalar << 20 | RETAIN_PREVIOUS << 26,
        0,
        2 << 24 | 1,
    ]))
}

#[test]
fn one_complete_split_memory_export_makes_one_record_per_instruction() {
    for stage in [Stage::Vertex, Stage::Pixel] {
        let mut b = Builder::new(stage, 0, &ControlConstants::default());
        b.alu_body(split_export(EXPORT_ADDRESS, 7, 8)).unwrap();
        assert_eq!(b.memexport_records, 0);
        for mask in 1..0xf {
            b.alu_body(split_export(EXPORT_DATA_LAST, mask, 0xf ^ mask))
                .unwrap();
            assert_eq!(b.memexport_records, mask);
        }
        for (vector, scalar) in [(0xf, 0x8), (0x8, 0xf), (0xf, 0xf)] {
            let before = b.memexport_records;
            b.alu_body(split_export(EXPORT_DATA_FIRST, vector, scalar))
                .unwrap();
            assert_eq!(b.memexport_records, before + 1);
        }
        let shader = b.finish();
        super::tests::validate(&shader.spirv);
    }
}

#[test]
#[ignore = "requires headless Vulkan with vertex stores"]
fn split_memory_export_keeps_vector_and_scalar_lanes() {
    let programs = [(0b0111, 0b1000), (0b1010, 0b1101)].map(|(vector, scalar)| {
        let mut b = Builder::new(Stage::Vertex, 0, &ControlConstants::default());
        let address = b.vconst([2.0, 8_388_608.0, 8_388_608.0, 0.0]);
        b.memory_export(EXPORT_ADDRESS, 0xf, address).unwrap();
        b.alu_body(split_export(EXPORT_DATA_FIRST, vector, scalar))
            .unwrap();
        assert_eq!(b.memexport_records, 1);
        b.finish()
    });
    let input = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0].map(f32::to_bits);
    if let Some(rows) = super::vertex_test::exports(programs, [input.as_slice()]) {
        // Both units select W in the second instruction, so W must be 1.0.
        let expected = [[1.0, 2.0, 3.0, 8.0], [8.0, 2.0, 8.0, 1.0]];
        assert_eq!(rows, [expected.map(|row| row.map(f32::to_bits))]);
    }
}

#[test]
fn branch_state_reaches_the_matching_loop_variables() {
    use StateRegister::*;
    let mut b = Builder::new(Stage::Pixel, 0, &ControlConstants::default());
    let condition = b.m.bool_constant(true);
    let states = [
        (Predicate, b.boolean, b.predicate, condition),
        (Previous, b.float, b.previous, b.fconst(1.0)),
        (Address, b.int, b.address, b.m.int_constant(2)),
        (Skip, b.int, b.skip, b.m.int_constant(3)),
        (TextureLod, b.float, b.texture_lod, b.fconst(4.0)),
        (GradientH, b.vec4, b.gradients[0], b.vconst([5.0; 4])),
        (GradientV, b.vec4, b.gradients[1], b.vconst([6.0; 4])),
    ];
    let before = b.state;
    b.branch_merging(condition, |b| {
        for (reg, _, _, value) in states {
            b.store_state(reg, value);
        }
        Ok(())
    })
    .unwrap();
    let merged = b.state;
    b.enter_loop();
    let count = b.body.iter().count();
    b.enter_loop();
    b.leave_loop();
    assert_eq!(b.body.iter().count(), count, "nested loop shares storage");
    b.leave_loop();
    for (reg, ty, pointer, value) in states {
        let slot = reg as usize;
        let phi = merged[slot];
        let loaded = b.load_state(reg);
        assert!(b.body.iter().any(|(op, words)| {
            op == op::PHI && words[..3] == [ty, phi, value] && words[4] == before[slot]
        }));
        assert!(b.body.iter().any(|i| i == (op::STORE, &[pointer, phi])));
        assert!(b
            .body
            .iter()
            .any(|i| i == (op::LOAD, &[ty, loaded, pointer])));
    }
}

fn reset_register(structured: bool) -> Translated {
    let mut shader = Builder::new(Stage::Vertex, 0, &ControlConstants::default());
    let row = shader.load_constant_at(0, ConstantAddress::Absolute);
    let x = shader.component(row, 0);
    let zero = shader.fconst(0.0);
    let condition = shader.compare(op::F_ORD_GREATER_THAN, x, zero, false);
    shader.store_state(StateRegister::Predicate, condition);
    let initial = shader.initial_register(2);
    shader.write(2, 0xf, false, row).unwrap();
    let reset = |b: &mut Builder| {
        let disabled = b.m.bool_constant(false);
        b.store_state(StateRegister::Predicate, disabled);
        b.write(2, 0xf, false, initial)
    };
    if structured {
        shader.branch_merging(condition, reset).unwrap();
    } else {
        shader.when_active(condition, reset).unwrap();
    }
    let result = shader.load_register(2);
    assert_ne!(result, initial, "the untaken path keeps the input register");
    shader.memory_export(EXPORT_ADDRESS, 0xf, initial).unwrap();
    shader
        .memory_export(EXPORT_DATA_FIRST, 0xf, result)
        .unwrap();
    shader.finish()
}

#[test]
fn conditional_register_value_validates_on_both_paths() {
    for structured in [false, true] {
        super::tests::validate(&reset_register(structured).spirv);
    }
}

#[test]
#[ignore = "requires headless Vulkan with vertex stores"]
fn conditionally_restoring_an_initial_value_keeps_the_other_arm() {
    let programs = [reset_register(false), reset_register(true)];
    let inputs = [[1.0_f32.to_bits(); 4], [(-1.0_f32).to_bits(); 4]];
    let Some(result) =
        super::vertex_test::exports(programs, inputs.iter().map(|row| row.as_slice()))
    else {
        return;
    };
    assert_eq!(result, vec![[[0; 4]; 2], [inputs[1]; 2]]);
}

#[test]
#[ignore = "requires headless Vulkan with vertex stores"]
fn partial_exports_zero_unwritten_channels_even_when_skipped() {
    let programs = [false, true].map(|branch| {
        let mut b = Builder::new(Stage::Vertex, 0, &ControlConstants::default());
        let row = b.load_constant_at(0, ConstantAddress::Absolute);
        let x = b.component(row, 0);
        let zero = b.fconst(0.0);
        let positive = b.compare(op::F_ORD_GREATER_THAN, x, zero, false);
        b.write(0, 0b0011, true, row).unwrap();
        let write_z = |b: &mut Builder| b.write(1, 0b0100, true, row);
        if branch {
            b.branch_merging(positive, write_z).unwrap();
        } else {
            b.when_active(positive, write_z).unwrap();
        }
        let [xy, z] = [0, 1].map(|i| {
            let output = b.stage_interface.outputs[i].unwrap();
            b.compute(op::LOAD, b.vec4, &[output])
        });
        let result = b.compute(op::F_ADD, b.vec4, &[xy, z]);
        let address = b.vconst([0.0; 4]);
        b.memory_export(EXPORT_ADDRESS, 0xf, address).unwrap();
        b.memory_export(EXPORT_DATA_FIRST, 0xf, result).unwrap();
        b.finish()
    });
    let pos = 1.0_f32.to_bits();
    let neg = (-1.0_f32).to_bits();
    let inputs = [[pos; 4], [neg; 4]];
    if let Some(result) =
        super::vertex_test::exports(programs, inputs.iter().map(|row| row.as_slice()))
    {
        assert_eq!(result, vec![[[pos, pos, pos, 0]; 2], [[neg, neg, 0, 0]; 2]]);
    }
}

fn pack_cf_pair(first: u64, second: u64) -> [u32; 3] {
    let combined = u128::from(first) | (u128::from(second) << 48);
    [
        combined as u32,
        (combined >> 32) as u32,
        (combined >> 64) as u32,
    ]
}

#[test]
fn scalar_ssa_registers_avoid_vec4_shuffles_and_preserve_computed_fetch_reach() {
    use crate::vertex_index_reach::Expr;

    // CF slot 0: EXEC(addr=2, cnt=3, seq=0b01_00_00 -> ALU, ALU, FETCH) + ALLOC Position
    // CF slot 1: EXEC_END(addr=5, cnt=1, seq=0 -> ALU export62) + NOP
    let exec = 1u64 << 44 | (1u64 << 4) << 16 | 3u64 << 12 | 2;
    let alloc_pos = 12u64 << 44 | 1u64 << 41;
    let exec_end = 2u64 << 44 | 1u64 << 12 | 5;

    // Slot 2: ADDv R1.xy__ = R0.xxxx, C255.xyzw (swizzle R0.xxxx = 0b01_10_11_00 = 0x6c)
    let add_index = [
        1 | (0b0011 << 16) | (SCALAR_NONE << 26),
        0x6c << 16,
        (0 << 24) | (1 << 31) | (0 << 16) | (255 << 8),
    ];
    // Slot 3: simultaneous read-before-write swap:
    //   ADDv R2.xy__ = R1.yx__, C0.xy__  (R1.yx__ swizzle: ch0->1 (+1), ch1->0 (+3) => 0b00_00_11_01 = 0x0d)
    //   ADDs R2.__z_ = R1.x + R1.y       (src3 swizzle: ch0->0 (0), ch3->1 (+2) => 0b10_00_00_00 = 0x80)
    let swap_alu = [
        2 | (2 << 8) | (0b0011 << 16) | (0b0100 << 20) | (0 << 26),
        (0x0d << 16) | 0x80,
        (0 << 24) | (1 << 31) | (1 << 29) | (1 << 16) | (0 << 8) | 1,
    ];
    // Slot 4: FETCH_VERTEX R3.xyzw = R1.x, FMT_32_32_32_32_FLOAT (38), stride=4, const=0
    let vfetch = [
        FETCH_VERTEX | (1 << 5) | (3 << 12),
        0x688 | (format::K_32_32_32_32_FLOAT << 16),
        4,
    ];
    // Slot 5: ADDv export62.xyzw = R3.xyzw, R2.xyzw
    let export_pos = [
        62 | (1 << 15) | (0b1111 << 16) | (SCALAR_NONE << 26),
        0,
        (0 << 24) | (1 << 31) | (1 << 30) | (3 << 16) | (2 << 8),
    ];

    let mut words = Vec::new();
    words.extend_from_slice(&pack_cf_pair(exec, alloc_pos));
    words.extend_from_slice(&pack_cf_pair(exec_end, 0));
    words.extend_from_slice(&add_index);
    words.extend_from_slice(&swap_alu);
    words.extend_from_slice(&vfetch);
    words.extend_from_slice(&export_pos);

    let translated =
        translate(&words, Stage::Vertex, 0, 0, 0, &ControlConstants::default()).unwrap();
    super::tests::validate(&translated.spirv);

    let mut insts = &translated.spirv[5..];
    while let Some(&word) = insts.first() {
        let size = (word >> 16) as usize;
        match word as u16 {
            // The epilogue extracts XY and XYZ. A register merge would produce four lanes.
            op::VECTOR_SHUFFLE => {
                let selectors = &insts[5..size];
                assert!(selectors.len() < 4, "unexpected vec4 shuffle {selectors:?}");
            }
            op::COMPOSITE_INSERT => panic!("unexpected insert in scalar SSA mode"),
            _ => {}
        }
        insts = &insts[size..];
    }
    assert_eq!(
        translated.vertex_computed,
        vec![Some(ComputedFetch {
            indices: vec![Expr::Add(
                Box::new(Expr::Index),
                Box::new(Expr::Constant {
                    vector: 255,
                    component: 0,
                }),
            )],
            fields: Vec::new(),
            stride: 4,
            words: 4,
        })]
    );
}

#[test]
fn spirv_loop_supports_relative_register_destinations_and_checks_bounds() {
    // CF 0: LOOP_START(L0, addr=3)
    // CF 1: EXEC(addr=3, cnt=1)
    // CF 2: LOOP_END(L0, addr=0)
    // CF 3: ALLOC Position
    // CF 4: EXEC_END(addr=4, cnt=1)
    let loop_start = 7u64 << 44 | 3;
    let loop_body = 1u64 << 44 | 1u64 << 12 | 3;
    let loop_end = 8u64 << 44;
    let alloc_pos = 12u64 << 44 | 1u64 << 41;
    let exec_end = 2u64 << 44 | 1u64 << 12 | 4;

    // Slot 3: ADDv R[4 + aL].xyz_ = C1.xyzw, C2.xyzw; RETAIN_PREV R[4 + aL].___w = C3.w
    let rel_alu = [
        4 | (1 << 6)
            | (4 << 8)
            | (1 << 14)
            | (0b0111 << 16)
            | (0b1000 << 20)
            | (RETAIN_PREVIOUS << 26),
        0,
        (0 << 24) | (1 << 16) | (2 << 8) | 3,
    ];
    // Slot 4: MAXv export62.xyzw = R5.xyzw, R5.xyzw
    let export_pos = [
        62 | (1 << 15) | (0b1111 << 16) | (SCALAR_NONE << 26),
        0,
        (2 << 24) | (1 << 31) | (1 << 30) | (5 << 16) | (5 << 8),
    ];

    let mut words = Vec::new();
    words.extend_from_slice(&pack_cf_pair(loop_start, loop_body));
    words.extend_from_slice(&pack_cf_pair(loop_end, alloc_pos));
    words.extend_from_slice(&pack_cf_pair(exec_end, 0));
    words.extend_from_slice(&rel_alu);
    words.extend_from_slice(&export_pos);

    // L0: count = 8, start = 0, step = 1 -> writes R4..=R11 via OpLoopMerge
    let mut control = ControlConstants::default();
    control.loops[0] = 8 | (0 << 8) | (1 << 16);
    let translated = translate(&words, Stage::Vertex, 0, 0, 0, &control).unwrap();
    super::tests::validate(&translated.spirv);

    let mut loop_merges = 0usize;
    let mut insts = &translated.spirv[5..];
    while let Some(&word) = insts.first() {
        let size = (word >> 16) as usize;
        if word as u16 == op::LOOP_MERGE {
            loop_merges += 1;
        }
        insts = &insts[size..];
    }
    assert_eq!(
        loop_merges, 1,
        "relative-dest loop must emit OpLoopMerge instead of unrolling"
    );

    // Out-of-bounds L0: count = 8, start = 58, step = 1 -> R[4 + 62] = R66 >= 64 -> error
    let mut oob = ControlConstants::default();
    oob.loops[0] = 8 | (58 << 8) | (1 << 16);
    let err = translate(&words, Stage::Vertex, 0, 0, 0, &oob).unwrap_err();
    assert!(
        err.contains("relative destination"),
        "expected relative destination bounds error, got: {err}"
    );
}

#[test]
fn spirv_loop_with_forward_condjmp_and_early_exit_break_validates_in_both_stages() {
    for stage in [Stage::Vertex, Stage::Pixel] {
        // CF 0: LOOP_START(L0, addr=7)
        // CF 1: EXEC(addr=5, cnt=1) -> PRED_SETGTs C0.w
        // CF 2: COND_JMP(addr=4, predicated=1, cond=1) -> intra-body if skipping CF 3
        // CF 3: EXEC(addr=6, cnt=1) -> ADDv R4.x = R4.x + C1.x
        // CF 4: COND_JMP(addr=7, predicated=1, cond=0) -> early-exit break past LOOP_END (CF 6)
        // CF 5: EXEC(addr=7, cnt=1) -> ADDv R4.y = R4.y + C2.y
        // CF 6: LOOP_END(L0, addr=0)
        // CF 7: EXEC(addr=8, cnt=1) -> ADDv R4.z = R4.z + C3.z
        // CF 8: ALLOC Position / Color
        // CF 9: EXEC_END(addr=9, cnt=1) -> export62 (VS) or export0 (PS) = R4
        let loop_start = 7u64 << 44 | 7;
        let cf1 = 1u64 << 44 | 1u64 << 12 | 5;
        let cf2 = 11u64 << 44 | 1u64 << 42 | 1u64 << 14 | 4;
        let cf3 = 1u64 << 44 | 1u64 << 12 | 6;
        let cf4 = 11u64 << 44 | 1u64 << 14 | 7;
        let cf5 = 1u64 << 44 | 1u64 << 12 | 7;
        let loop_end = 8u64 << 44;
        let cf7 = 1u64 << 44 | 1u64 << 12 | 8;
        let alloc = if stage == Stage::Vertex {
            12u64 << 44 | 1u64 << 41
        } else {
            12u64 << 44 | 2u64 << 41
        };
        let exec_end = 2u64 << 44 | 1u64 << 12 | 9;

        // Slot 5: MAXv R0.____ = C0, C0; PRED_SETGTs (29) R0.____ = C0.w
        let set_pred = [29 << 26, 0, 2 << 24];
        // Slot 6: ADDv R4.x___ = R4.xyzw, C1.xyzw
        let add_x = [
            4 | (0b0001 << 16) | (SCALAR_NONE << 26),
            0,
            (1 << 31) | (4 << 16) | (1 << 8),
        ];
        // Slot 7: ADDv R4._y__ = R4.xyzw, C2.xyzw
        let add_y = [
            4 | (0b0010 << 16) | (SCALAR_NONE << 26),
            0,
            (1 << 31) | (4 << 16) | (2 << 8),
        ];
        // Slot 8: ADDv R4.__z_ = R4.xyzw, C3.xyzw
        let add_z = [
            4 | (0b0100 << 16) | (SCALAR_NONE << 26),
            0,
            (1 << 31) | (4 << 16) | (3 << 8),
        ];
        let export_dest = if stage == Stage::Vertex { 62 } else { 0 };
        let export = [
            export_dest | (1 << 15) | (0b1111 << 16) | (SCALAR_NONE << 26),
            0,
            (2 << 24) | (1 << 31) | (1 << 30) | (4 << 16) | (4 << 8),
        ];

        let mut words = Vec::new();
        words.extend_from_slice(&pack_cf_pair(loop_start, cf1));
        words.extend_from_slice(&pack_cf_pair(cf2, cf3));
        words.extend_from_slice(&pack_cf_pair(cf4, cf5));
        words.extend_from_slice(&pack_cf_pair(loop_end, cf7));
        words.extend_from_slice(&pack_cf_pair(alloc, exec_end));
        for slot in [set_pred, add_x, add_y, add_z, export] {
            words.extend_from_slice(&slot);
        }

        let mut control = ControlConstants::default();
        control.loops[0] = 3 | (0 << 8) | (1 << 16);
        let translated = translate(&words, stage, 0, 0, 0, &control).unwrap();
        super::tests::validate(&translated.spirv);

        let inspected = inspect_interface(&DecodedShader::new(&words), stage, &control, 0, 0)
            .unwrap()
            .expect("structured loops with forward jumps can be inspected");
        assert_eq!(inspected.interface_difference(&translated), None);

        let mut loop_merges = 0usize;
        let mut insts = &translated.spirv[5..];
        while let Some(&word) = insts.first() {
            let size = (word >> 16) as usize;
            if word as u16 == op::LOOP_MERGE {
                loop_merges += 1;
            }
            insts = &insts[size..];
        }
        assert_eq!(
            loop_merges, 1,
            "3-iteration loop with forward CondJmps must emit OpLoopMerge in {stage:?}"
        );
    }
}

#[test]
fn vertex_skip_span_coalesces_predicated_clauses_and_batches_cross_clause_dot4s() {
    // CF 0: EXEC(addr=3, cnt=1) -> PRED_SETGTs C0.w
    // CF 1: COND_JMP(addr=4, predicated=1, cond=0) -> jumps past CF 2..=CF 3 to CF 4
    // CF 2: CONDPREDEXEC(addr=4, cnt=3, cond=1) -> DOT4 R3.x, NOP pad, DOT4 R3.y
    // CF 3: CONDPREDEXEC(addr=7, cnt=2, cond=1) -> DOT4 R3.z, DOT4 R3.w
    // CF 4: ALLOC Position
    // CF 5: EXEC_END(addr=9, cnt=1) -> MAXv export62 = R3, R3
    let cf0 = 1u64 << 44 | 1u64 << 12 | 3;
    let cf1 = 11u64 << 44 | 1u64 << 14 | 4;
    let cf2 = 5u64 << 44 | 1u64 << 42 | 3u64 << 12 | 4;
    let cf3 = 5u64 << 44 | 1u64 << 42 | 2u64 << 12 | 7;
    let cf4 = 12u64 << 44 | 1u64 << 41;
    let cf5 = 2u64 << 44 | 1u64 << 12 | 9;

    let set_pred = [29 << 26, 0, 2 << 24];
    let plain_dot = |lane: u32| -> [u32; 3] {
        [
            3 | (1 << (16 + lane)) | (SCALAR_NONE << 26),
            0,
            (15 << 24) | (0 << 16) | ((lane + 1) << 8),
        ]
    };
    let pure_nop = [RETAIN_PREVIOUS << 26, 0, 2 << 24];
    let export_pos = [
        62 | (1 << 15) | (0b1111 << 16) | (SCALAR_NONE << 26),
        0,
        (2 << 24) | (1 << 31) | (1 << 30) | (3 << 16) | (3 << 8),
    ];

    let mut words = Vec::new();
    words.extend_from_slice(&pack_cf_pair(cf0, cf1));
    words.extend_from_slice(&pack_cf_pair(cf2, cf3));
    words.extend_from_slice(&pack_cf_pair(cf4, cf5));
    words.extend_from_slice(&set_pred);
    words.extend_from_slice(&plain_dot(0));
    words.extend_from_slice(&pure_nop);
    words.extend_from_slice(&plain_dot(1));
    words.extend_from_slice(&plain_dot(2));
    words.extend_from_slice(&plain_dot(3));
    words.extend_from_slice(&export_pos);

    let translated =
        translate(&words, Stage::Vertex, 0, 0, 0, &ControlConstants::default()).unwrap();
    super::tests::validate(&translated.spirv);

    let mut no_contract = 0usize;
    let mut insts = &translated.spirv[5..];
    while let Some(&word) = insts.first() {
        let size = (word >> 16) as usize;
        if word as u16 == op::DECORATE && insts[2] == value::DECORATION_NO_CONTRACTION {
            no_contract += 1;
        }
        insts = &insts[size..];
    }
    assert_eq!(
        no_contract, 25,
        "4 DOT4 rows across CONDPREDEXEC + NOP inside skip-span must batch into one 25-op vec4 compensated reduction (instead of 4 * 15 = 60)"
    );
}

/// Instructions of `opcode` in a module (after the 5-word header)
fn count_opcode(spirv: &[u32], opcode: u16) -> usize {
    let mut index = 5;
    let mut count = 0;
    while index < spirv.len() {
        let word = spirv[index];
        if word as u16 == opcode {
            count += 1;
        }
        index += ((word >> 16) as usize).max(1);
    }
    count
}

/// A register written where a predicate holds, guarded as `guarded` chooses for `stage`
fn guarded_write(stage: Stage, samples: bool) -> Translated {
    let mut shader = Builder::new(stage, 0, &ControlConstants::default());
    let row = shader.load_constant_at(0, ConstantAddress::Absolute);
    let x = shader.component(row, 0);
    let zero = shader.fconst(0.0);
    let condition = shader.compare(op::F_ORD_GREATER_THAN, x, zero, false);
    shader
        .guarded(condition, samples, |b| b.write(2, 0xf, false, row))
        .unwrap();
    let result = shader.load_register(2);
    if stage == Stage::Vertex {
        shader.memory_export(EXPORT_ADDRESS, 0xf, row).unwrap();
        shader
            .memory_export(EXPORT_DATA_FIRST, 0xf, result)
            .unwrap();
    } else {
        shader.write(0, 0xf, true, result).unwrap();
    }
    shader.finish()
}

#[test]
fn pixel_guards_without_samples_branch_and_with_samples_keep_the_lane_mask() {
    // With samples every lane of the quad keeps running: the lane mask's select
    let masked = guarded_write(Stage::Pixel, true);
    super::tests::validate(&masked.spirv);
    // Without samples: one more selection (the branch), a select less per written channel
    // (the shader's own end adds selections and selects to both)
    let branch = guarded_write(Stage::Pixel, false);
    super::tests::validate(&branch.spirv);
    let merges = |t: &Translated| count_opcode(&t.spirv, op::SELECTION_MERGE);
    let selects = |t: &Translated| count_opcode(&t.spirv, op::SELECT);
    assert_eq!(merges(&branch), merges(&masked) + 1);
    assert!(selects(&branch) < selects(&masked));
    // Vertex shaders keep the lane mask
    let vertex = guarded_write(Stage::Vertex, false);
    let vertex_masked = guarded_write(Stage::Vertex, true);
    super::tests::validate(&vertex.spirv);
    assert_eq!(merges(&vertex), merges(&vertex_masked));
    assert_eq!(vertex.spirv, vertex_masked.spirv);
}

#[test]
fn relative_writes_cover_only_reached_registers_and_report_the_first_overflow() {
    assert_eq!(relative_registers(4, 2, -2, 4), Ok(0b1010101));
    assert_eq!(relative_registers(4, 59, 0, 8), Ok(1 << 63));
    assert_eq!(
        relative_registers(4, 2, -2, 6),
        Err("relative destination r4 + aL -6".into())
    );
}

/// EXEC of 4 instructions twice, `guarded`, then EXEC_END exporting R2
fn flagged_program(stage: Stage, guarded: u64) -> Vec<u32> {
    let export = if stage == Stage::Vertex { 62 } else { 0 };
    let row = |dest: u32| {
        [
            dest | 0xF << 16 | SCALAR_NONE << 26,
            0,
            2 << 24 | 2 << 16 | 2 << 8,
        ]
    };
    let mut words = Vec::new();
    let exec = 1u64 << 44 | 4 << 12 | 3;
    words.extend_from_slice(&pack_cf_pair(exec, exec));
    words.extend_from_slice(&pack_cf_pair(guarded, 12u64 << 44 | 1 << 41));
    words.extend_from_slice(&pack_cf_pair(2u64 << 44 | 1 << 12 | 7, 0));
    // The guarded R2 = C2 + C2 and the export of R2
    let doubled = [2 | 0xF << 16 | SCALAR_NONE << 26, 0, 2 << 16 | 2 << 8];
    let mut exported = row(export | 1 << 15);
    exported[2] |= 1 << 31 | 1 << 30;
    for slot in [row(1), row(2), row(3), row(4), exported, doubled] {
        words.extend_from_slice(&slot);
    }
    words
}

fn with_bool(index: u32, value: bool) -> ControlConstants {
    let mut control = ControlConstants::default();
    control.bools[index as usize / 32] = u32::from(value) << (index % 32);
    control
}

/// The translation under both values of bool `index`, checked against the inspection
fn both_values(stage: Stage, words: &[u32], index: u32) -> [Translated; 2] {
    [false, true].map(|value| {
        let control = with_bool(index, value);
        let translated = translate(words, stage, 0, 0, 0, &control).unwrap();
        super::tests::validate(&translated.spirv);
        let inspected = inspect_interface(&DecodedShader::new(words), stage, &control, 0, 0)
            .unwrap()
            .expect("no loops or memory exports");
        assert_eq!(inspected.interface_difference(&translated), None);
        translated
    })
}

#[test]
fn a_light_flag_is_read_by_one_shader_for_both_values() {
    for (stage, index, other_half) in [(Stage::Vertex, 7, 135), (Stage::Pixel, 129, 1)] {
        let guarded = |flag: u64| 3u64 << 44 | 1 << 42 | flag << 34 | 1 << 12 | 8;
        let words = flagged_program(stage, guarded(index as u64));
        let [off, on] = both_values(stage, &words, index);
        assert!(off.spirv == on.spirv, "{stage:?}");
        assert_eq!(on.flags, [1 << (index % 32), 0, 0, 0]);
        // The block holds only the stage's own flags
        let words = flagged_program(stage, guarded(other_half as u64));
        let [off, on] = both_values(stage, &words, other_half);
        assert!(off.spirv != on.spirv, "{stage:?}");
        assert_eq!(on.flags, [0; 4]);
    }
}

#[test]
fn flags_of_heavy_clauses_exports_and_jumps_stay_baked() {
    let heavy = 3u64 << 44 | 1 << 42 | 129 << 34 | 4 << 12 | 3;
    let export = 3u64 << 44 | 1 << 42 | 129 << 34 | 1 << 12 | 7;
    let jump = 11u64 << 44 | 1 << 42 | 129 << 34 | 4;
    for guarded in [heavy, export, jump] {
        let words = flagged_program(Stage::Pixel, guarded);
        assert_eq!(
            DecodedShader::new(&words).flags(Stage::Pixel).words(),
            [0; 4]
        );
    }
}

/// A loop over `body` instructions `R[1 + aL or not] = C1 + C2`, then the position export
fn looped_program(id: u64, body: u64, relative: bool) -> Vec<u32> {
    let loop_start = 7u64 << 44 | id << 16 | 3;
    // A clause holds at most 7 instructions
    let first = 1u64 << 44 | 4 << 12 | 3;
    let second = 1u64 << 44 | (body - 4) << 12 | 7;
    let loop_end = 8u64 << 44 | id << 16;
    let position = 12u64 << 44 | 1 << 41;
    let exec_end = 2u64 << 44 | 1 << 12 | (3 + body);
    let add = [
        1 | u32::from(relative) << 6 | 0xF << 16 | SCALAR_NONE << 26,
        0,
        1 << 16 | 2 << 8,
    ];
    let export = [
        62 | 1 << 15 | 0xF << 16 | SCALAR_NONE << 26,
        0,
        2 << 24 | 1 << 31 | 1 << 30 | 1 << 16 | 1 << 8,
    ];
    let mut words = Vec::new();
    words.extend(pack_cf_pair(loop_start, first));
    words.extend(pack_cf_pair(second, loop_end));
    words.extend(pack_cf_pair(position, exec_end));
    for _ in 0..body {
        words.extend(add);
    }
    words.extend(export);
    words
}

fn with_loop(id: usize, count: u32) -> Translated {
    let words = looped_program(id as u64, 8, false);
    let mut control = ControlConstants::default();
    control.loops[id] = count | 1 << 16;
    let translated = translate(&words, Stage::Vertex, 0, 0, 0, &control).unwrap();
    super::tests::validate(&translated.spirv);
    let decoded = DecodedShader::new(&words);
    let inspected = inspect_interface(&decoded, Stage::Vertex, &control, 0, 0)
        .unwrap()
        .expect("no jumps or memory exports");
    assert_eq!(inspected.interface_difference(&translated), None);
    translated
}

#[test]
fn one_shader_serves_every_count_of_a_large_loop_but_none() {
    let [once, few, most] = [1, 14, 255].map(|count| with_loop(5, count));
    assert!(once.spirv == few.spirv && few.spirv == most.spirv);
    assert_eq!(few.loop_counts, [0, 0xFF00, 0, 0]);
    let never = with_loop(5, 0);
    assert!(never.spirv != few.spirv);
    assert_eq!(never.constants, 0, "a skipped loop reads nothing");
    // The vertex block holds loop constants 0-15 only
    let [few, more] = [4, 14].map(|count| with_loop(20, count));
    assert!(few.spirv != more.spirv);
    assert_eq!(few.loop_counts, [0; 4]);
}

#[test]
fn only_relative_writes_keep_a_loops_count() {
    let reads = |body, relative| {
        let words = looped_program(5, body, relative);
        DecodedShader::new(&words).loops(Stage::Vertex).has(5)
    };
    assert!(reads(8, false));
    assert!(reads(5, false));
    assert!(!reads(8, true));
}

#[test]
fn nested_loops_share_one_shader_and_a_budget_of_one_copy() {
    // Loop 5 around loop 6 around one clause of 4 additions
    let start = |id: u64| 7u64 << 44 | id << 16 | 4;
    let end = |id: u64| 8u64 << 44 | id << 16;
    let mut words = Vec::new();
    words.extend(pack_cf_pair(start(5), start(6)));
    words.extend(pack_cf_pair(1u64 << 44 | 4 << 12 | 4, end(6)));
    words.extend(pack_cf_pair(end(5), 12u64 << 44 | 1 << 41));
    words.extend(pack_cf_pair(2u64 << 44 | 1 << 12 | 8, 0));
    words.extend(&looped_program(5, 5, false)[9..9 + 4 * 3]);
    words.extend(&looped_program(5, 5, false)[9 + 5 * 3..]);
    let shader = |counts: [u32; 2]| {
        let mut control = ControlConstants::default();
        control.loops[5..7].copy_from_slice(&counts);
        let translated = translate(&words, Stage::Vertex, 0, 0, 0, &control).unwrap();
        super::tests::validate(&translated.spirv);
        let decoded = DecodedShader::new(&words);
        let inspected = inspect_interface(&decoded, Stage::Vertex, &control, 0, 0)
            .unwrap()
            .expect("no jumps or memory exports");
        assert_eq!(inspected.interface_difference(&translated), None);
        translated.spirv
    };
    // 255 * 255 * 4 instructions written out would be far past the limit
    assert!(shader([2, 3]) == shader([255, 255]));
    assert!(shader([2, 3]) != shader([2, 0]));
}

#[test]
#[ignore = "requires headless Vulkan with vertex stores"]
fn loop_counts_are_unpacked_from_their_byte() {
    let programs = [6, 15].map(|id| {
        let mut b = Builder::new(Stage::Vertex, 0, &ControlConstants::default());
        let count = b.loop_count(id);
        let value = b.compute(op::CONVERT_S_TO_F, b.float, &[count]);
        let result = b.compute(op::COMPOSITE_CONSTRUCT, b.vec4, &[value; 4]);
        let address = b.vconst([0.0; 4]);
        b.memory_export(EXPORT_ADDRESS, 0xf, address).unwrap();
        b.memory_export(EXPORT_DATA_FIRST, 0xf, result).unwrap();
        b.finish()
    });
    let mut control = ControlConstants::default();
    control.loops[6] = 0x0001_0011;
    control.loops[15] = 0x0001_00C8;
    let mut block = vec![0; VERTEX_LOOPS_VECTOR as usize * 4];
    block.extend(control.stage_loop_counts(Stage::Vertex));
    if let Some(result) = super::vertex_test::exports(programs, [block.as_slice()]) {
        assert_eq!(
            result,
            vec![[[17.0_f32.to_bits(); 4], [200.0_f32.to_bits(); 4]]]
        );
    }
}
