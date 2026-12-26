// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use super::*;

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
fn padded_shaders_share_only_unreferenced_slots_and_matching_state() {
    let mut variants = shader_variants::ShaderVariants::default();
    let mut key = |words: &[u32], stage, kinds| {
        variants
            .resolve(
                (words, frey_gpu::renderer::shader_hash(words)),
                stage,
                0,
                |_| kinds,
                &shader::ControlConstants::default(),
                0,
            )
            .key
    };
    let end = (2u64 << 44) | (1 << 12) | 1;
    let mut words = pack_cf(&[end, 0]);
    words.extend([1, 2, 3, 0, 4, 5]);
    let first = key(&words, Stage::Pixel, (0, 0));
    words[8] ^= 1;
    assert_eq!(key(&words, Stage::Pixel, (0, 0)), first);
    assert_ne!(key(&words, Stage::Vertex, (0, 0)), first);
    assert_ne!(key(&words, Stage::Pixel, (1, 0)), first);
    words[5] ^= 1;
    assert_ne!(key(&words, Stage::Pixel, (0, 0)), first);

    // A branch can reach a conditional EXEC after the first end clause.
    words[..3].copy_from_slice(&pack_cf(&[end, (3u64 << 44) | (1 << 12) | 2]));
    let used = key(&words, Stage::Pixel, (0, 0));
    words[8] ^= 1;
    assert_ne!(key(&words, Stage::Pixel, (0, 0)), used);
}

/// Two loops writing r[aL]: such a loop's count stays a part of its shader (`RuntimeLoops`)
fn loops_with_baked_counts() -> Vec<u32> {
    let mut words = synthetic_loops(2, true);
    let addition = words.len() - 2 * 3;
    words[addition] |= 1 << 6;
    words
}

#[test]
fn colliding_shader_variants_keep_distinct_stable_keys() {
    let words = loops_with_baked_counts();
    let mut variants = shader_variants::ShaderVariants::default();
    let mut key = |first, second| {
        let mut control = shader::ControlConstants::default();
        control.loops[..2].copy_from_slice(&[first, second]);
        let variant = variants.resolve(
            (&words, 0x12345678),
            Stage::Vertex,
            0,
            |_| (0, 0),
            &control,
            0,
        );
        (variant.key, variant.collisions)
    };
    let a = key(0x10001, 0x10001);
    let b = key(0x10003, 0x10101);
    assert_eq!((a.1, b.1), (0, 1));
    assert_ne!(a.0, b.0);
    assert_eq!(key(0x10001, 0x10001), a);
    assert_eq!(key(0x10003, 0x10101), b);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn audit_deep_shader_control_key_collision() {
    let words = loops_with_baked_counts();
    assert_eq!(shader::control_constants_used(&words).1, [0, 1]);
    let mut a = shader::ControlConstants::default();
    a.loops[0] = 0x10001;
    a.loops[1] = 0x10001;
    let mut b = a;
    b.loops[0] = 0x10003;
    b.loops[1] = 0x10101;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    let key = |renderer: &mut VulkanRenderer, control| {
        renderer.control = control;
        renderer
            .shader(&words, 0x12345678, Stage::Vertex, 0, None, false)
            .unwrap()
            .key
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
    let vertex_code = |key| {
        renderer.shaders[&key]
            .as_ref()
            .unwrap()
            .module
            .get_or_build()
            .unwrap()
            .vertex_spirv
            .as_ref()
            .unwrap()
    };
    assert!(vertex_code(ka) != vertex_code(kb));
}

#[test]
fn unbiased_clip_only_specializes_vertex_shader_keys() {
    let mut variants = shader_variants::ShaderVariants::default();
    let words = synthetic_loops(1, true);
    for stage in [Stage::Vertex, Stage::Pixel] {
        let mut key = |enabled| {
            let control = shader::ControlConstants {
                clip_unbiased_depth: enabled,
                ..Default::default()
            };
            variants
                .resolve((&words, 0x12345678), stage, 0, |_| (0, 0), &control, 0)
                .key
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
