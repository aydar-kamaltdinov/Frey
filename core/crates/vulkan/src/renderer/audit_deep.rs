// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use super::*;

// Generated from VulkanRenderer::shader's exact key calculation on 211d370.
#[allow(unused_assignments)]
fn extracted_key(words_hash: u64, words: &[u32], control: shader::ControlConstants) -> u64 {
    let stage = Stage::Vertex;
    let variant = 0u64;
    let (volumes, cubes) = (0u32, 0u32);
    let (bools, loops) = shader::control_constants_used(words);
    let mut control = control;
    let mut control_key = 0u64;
    for index in &bools {
        control_key = control_key.rotate_left(5)
            ^ (*index as u64) << 1
            ^ (control.bools[(*index / 32) as usize % 8] >> (index % 32) & 1) as u64;
    }
    for id in &loops {
        control_key = control_key.rotate_left(7)
            ^ (*id as u64) << 32
            ^ control.loops[*id as usize % 32] as u64;
    }
    if stage == Stage::Pixel {
        control_key ^= (control.float10_targets as u64) << 56;
        control_key ^= (control.unorm_targets as u64) << 48;
        control_key ^= (control.param_gen as u64) << 20;
        control_key ^= (control.depth_export as u64) << 61;
        control.patch = 0;
    } else {
        control_key ^= (control.patch as u64) << 40;
        control.float10_targets = 0;
        control.unorm_targets = 0;
        control.param_gen = 0;
        control.depth_export = false;
    }
    let key = words_hash
        ^ variant.wrapping_mul(0xD6E8_FEB8_6659_FD93)
        ^ (volumes as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (cubes as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ control_key.wrapping_mul(0x1656_67B1_9E37_79F9);

    key
}

fn pack_cf(clauses: &[u64]) -> Vec<u32> {
    clauses
        .chunks(2)
        .flat_map(|pair| {
            let slot = pair[0] as u128 | ((pair.get(1).copied().unwrap_or(0) as u128) << 48);
            [slot as u32, (slot >> 32) as u32, (slot >> 64) as u32]
        })
        .collect()
}

fn synthetic_loops(depth: usize, sequential: bool) -> Vec<u32> {
    let start = |id: usize| (7u64 << 44) | ((id as u64) << 16);
    let end = 8u64 << 44;
    let mut clauses = Vec::new();
    if sequential {
        for id in 0..depth {
            clauses.extend([start(id), 0, end]);
        }
    } else {
        for id in 0..depth {
            clauses.push(start(id));
        }
        clauses.push(0);
        for _ in 0..depth {
            clauses.push(end);
        }
    }
    clauses.push(2u64 << 44); // Final EXEC_END exports the loop result
    let alu_address = clauses.len().div_ceil(2) as u64;
    for clause in &mut clauses {
        if *clause == 0 {
            *clause = (1u64 << 44) | (1 << 12) | alu_address;
        }
    }
    *clauses.last_mut().unwrap() = (2u64 << 44) | (1 << 12) | (alu_address + 1);
    let mut words = pack_cf(&clauses);
    // ADDv r0 = r0 + c0, then export position = r0 + r0. With c0 != 0,
    // changing the number of iterations changes the exported position.
    let alu = (0xfu128 << 16) | (63u128 << 26) | (1u128 << 95);
    let export = alu | 62 | (1u128 << 15) | (1u128 << 94);
    for slot in [alu, export] {
        words.extend([slot as u32, (slot >> 32) as u32, (slot >> 64) as u32]);
    }
    words
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn audit_deep_shader_control_key_collision() {
    let words = synthetic_loops(2, true);
    assert_eq!(shader::control_constants_used(&words).1, [0, 1]);
    let mut a = shader::ControlConstants::default();
    a.loops[0] = 0x10001;
    a.loops[1] = 0x10001;
    let mut b = a;
    b.loops[0] = 0x10003;
    b.loops[1] = 0x10101;
    // The old folded key of both states is the same
    assert_eq!(
        extracted_key(0x12345678, &words, a),
        extracted_key(0x12345678, &words, b)
    );
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let key = |renderer: &mut VulkanRenderer, control| {
        renderer.control = control;
        renderer
            .shader(
                &words,
                0x12345678,
                Stage::Vertex,
                0,
                (0, 0),
                false,
                renderer.control,
            )
            .unwrap()
    };
    let (ka, kb) = (key(&mut renderer, a), key(&mut renderer, b));
    assert_ne!(
        ka, kb,
        "different loop constants must get their own cache entries"
    );
    assert_eq!(
        key(&mut renderer, a),
        ka,
        "the first state finds its own entry again"
    );
    let spirv_hash = |key| {
        renderer.shaders[&key]
            .as_ref()
            .unwrap()
            .module
            .get_or_build()
            .unwrap()
            .spirv_hash
    };
    assert_ne!(spirv_hash(ka), spirv_hash(kb));
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn unbiased_clip_only_specializes_vertex_shader_keys() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let words = synthetic_loops(1, true);
    for stage in [Stage::Vertex, Stage::Pixel] {
        let mut key = |enabled| {
            let control = shader::ControlConstants {
                clip_unbiased_depth: enabled,
                ..Default::default()
            };
            renderer
                .shader_variant_key(&words, 0x12345678, stage, 0, (0, 0), control)
                .0
        };
        let plain = key(false);
        assert_eq!(plain != key(true), stage == Stage::Vertex);
        assert_eq!(plain, key(false));
    }
}

#[test]
fn audit_deep_empty_shader_returns_error() {
    let result = std::panic::catch_unwind(|| {
        shader::translate(&[], Stage::Vertex, 0, 0, 0, &Default::default())
    });
    assert!(
        matches!(result, Ok(Err(_))),
        "Empty shader must be a recoverable error, not a host panic"
    );
}

#[test]
#[ignore = "Microbenchmark: run explicitly in release mode with one test thread"]
fn audit_deep_bench_shader_nested_loops() {
    for count in [1u32, 4, 8, 16, 32] {
        let words = synthetic_loops(3, false);
        let mut control = shader::ControlConstants::default();
        control.loops[..3].fill(count);
        let mut samples = Vec::new();
        let mut length = 0;
        for _ in 0..5 {
            let started = std::time::Instant::now();
            let translated = shader::translate(&words, Stage::Vertex, 0, 0, 0, &control);
            samples.push(started.elapsed().as_nanos());
            // Past the unroll budget the translation is refused (a draw error), early
            length = translated.as_ref().map_or(0, |t| t.spirv.len());
            std::hint::black_box(&translated);
        }
        samples.sort();
        eprintln!("shader depth=3 count={count} input_words={} body_copies={} spirv_words={length} median_ms={:.3}", words.len(), count.pow(3), samples[2] as f64/1e6);
    }
}
