// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use super::*;

#[test]
fn fragment_prebuild_and_pipeline_use_draw_alpha_to_coverage() {
    assert!(draw_alpha_to_coverage(false, ALPHA_TO_MASK_ENABLE));
    assert!(draw_alpha_to_coverage(
        false,
        ALPHA_TEST_ENABLE | ALPHA_TO_MASK_ENABLE,
    ));
    assert!(!draw_alpha_to_coverage(false, ALPHA_TEST_ENABLE));
    assert!(!draw_alpha_to_coverage(true, ALPHA_TO_MASK_ENABLE));
}

fn key(format: u32) -> PipelineKey {
    PipelineKey {
        vertex: 1,
        pixel: 2,
        blend: [0; MAX_TARGETS],
        color_mask: 0xF,
        alpha_to_coverage: false,
        targets: 1,
        cull: 0,
        topology: vk::PrimitiveTopology::TRIANGLE_LIST.as_raw(),
        depth: 0,
        formats: pipeline_attachment_formats(
            [
                Some(TargetKey {
                    base: 0,
                    format,
                    pitch: 1280,
                    samples: 1,
                    msaa: 0,
                }),
                None,
                None,
                None,
            ],
            GammaTargets::default(),
        ),
        clip_disabled: false,
        samples: 1,
    }
}

#[test]
fn pipeline_statistics_preserve_samples_and_point_topology() {
    let base = key(0);
    let multisampled = PipelineKey { samples: 4, ..base };
    let other = PipelineKey {
        vertex: 7,
        pixel: 9,
        ..base
    };
    let points = PipelineKey {
        topology: vk::PrimitiveTopology::POINT_LIST.as_raw(),
        ..base
    };
    assert!(base.without_shaders() == other.without_shaders());
    assert!(base.without_shaders() != multisampled.without_shaders());
    assert!(base.without_dynamic_state() != multisampled.without_dynamic_state());
    assert!(base.without_dynamic_state() != points.without_dynamic_state());
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn interpreter_measurement_before_first_draw_is_empty() {
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    assert!(renderer.measure_interpreter().contains("no pipelines"));

    let base = key(0);
    renderer.note_pipeline_variant(base);
    renderer.note_pipeline_variant(PipelineKey { samples: 4, ..base });
    assert_eq!(renderer.pipeline_variant_fields.len(), 1);
    assert_eq!(renderer.pipeline_variant_fields["samples"], 1);
}

#[test]
fn attachment_formats_reuse_pipelines_for_guest_formats_with_the_same_vk_format() {
    let float10 = key(COLOR_2_10_10_10_FLOAT);
    let float16 = key(7);
    assert!(float10 == float16);
    assert!(float10 != key(0));
    assert_eq!(
        color_formats(&float10, 1),
        &[vk::Format::R16G16B16A16_SFLOAT]
    );
    assert_eq!(
        color_formats(&float10, MAX_TARGETS),
        &[
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::UNDEFINED,
            vk::Format::UNDEFINED,
            vk::Format::UNDEFINED,
        ],
    );
}
