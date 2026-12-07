// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use super::*;

fn reset_register(structured: bool) -> Translated {
    let mut shader = Builder::new(Stage::Vertex, 0, &ControlConstants::default());
    let row = shader.load_constant_at(0, false);
    let x = shader.component(row, 0);
    let zero = shader.fconst(0.0);
    let condition = shader.compare(op::F_ORD_GREATER_THAN, x, zero, false);
    shader.store_predicate(condition);
    let initial = shader.initial_register(2);
    shader.write(2, 0xf, false, row).unwrap();
    let reset = |b: &mut Builder| {
        let disabled = b.m.bool_constant(false);
        b.store_predicate(disabled);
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
