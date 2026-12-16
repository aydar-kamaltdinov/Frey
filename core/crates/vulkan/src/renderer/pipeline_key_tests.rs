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

#[test]
fn attachment_formats_reuse_pipelines_for_guest_formats_with_the_same_vk_format() {
    let key = |format| PipelineKey {
        vertex: 1,
        pixel: 2,
        blend: [0; MAX_TARGETS],
        color_mask: 0xF,
        alpha_to_coverage: false,
        targets: 1,
        cull: 0,
        topology: vk::PrimitiveTopology::TRIANGLE_LIST.as_raw(),
        depth: 0,
        formats: pipeline_attachment_formats([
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
        ]),
        clip_disabled: false,
        samples: 1,
    };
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
