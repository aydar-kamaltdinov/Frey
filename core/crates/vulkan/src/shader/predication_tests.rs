// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use super::*;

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
    assert!(b.body.iter().any(|(opcode, words)| {
        opcode == op::F_MUL && words[1] == product && words[3] == old
    }));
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
        assert!(b.body.iter().any(|i| i == (op::LOAD, &[ty, loaded, pointer])));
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
