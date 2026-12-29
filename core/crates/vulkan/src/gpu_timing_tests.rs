// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Synthetic timestamp lifecycle regression, using ordinary renderer submissions and
//! their existing fences. No title data or shaders are needed: color clears exercise
//! GPU work and exact readback while in-flight slots and their query pools recycle.

use super::submission::SUBMISSION_SLOTS;
use super::*;

#[derive(Default)]
struct ClearBus(frey_gpu::registers::Registers);

impl GpuBus for ClearBus {
    fn read_physical(&mut self, _: u32) -> u32 {
        0
    }
    fn write_physical(&mut self, _: u32, _: u32) {}
    fn registers(&mut self) -> &mut frey_gpu::registers::Registers {
        &mut self.0
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device with timestamp support"]
fn timestamp_intervals_complete_after_existing_fences_and_slot_reuse() {
    const WIDTH: u32 = 8;
    const HEIGHT: u32 = 8;
    let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
    assert!(renderer.context.device.timestamp_valid_bits > 0);
    assert!(renderer
        .context
        .device
        .timestamp_period
        .is_some_and(|period| period > 0.0 && period.is_finite()));
    let target = TargetKey {
        base: 0,
        pitch: WIDTH,
        format: 0,
        samples: 1,
        msaa: 0,
    };
    let rect = vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: vk::Extent2D {
            width: WIDTH,
            height: HEIGHT,
        },
    };
    let mut bus = ClearBus::default();
    let mut slots = std::collections::HashSet::new();
    let mut reused = false;
    for index in 0..SUBMISSION_SLOTS * 2 + 1 {
        reused |= !slots.insert(renderer.slot.command_pool);
        let clear = if index % 2 == 0 {
            0xFF12_3456
        } else {
            0xFF65_4321
        };
        bus.0.set(reg::RB_COLOR_CLEAR, clear);
        renderer
            .clear_rect(&mut bus, target, rect, true, false)
            .unwrap();
        // Reverse the pattern on reuse, so an old query cannot pass for a
        // timestamp written by the current submission.
        let early = (index + index / SUBMISSION_SLOTS) % 2 == 0;
        if early {
            renderer.rec.early_commands(|_, _| {});
            renderer.rec.hand_over();
        }
        renderer.flush().unwrap();
        assert_eq!(renderer.in_flight.back().unwrap().has_early_commands, early);
    }
    assert_eq!(slots.len(), SUBMISSION_SLOTS);
    assert!(
        reused,
        "the query pools must be reset and written a second time"
    );
    renderer.finish().unwrap();
    let (count, total_ns, longest_ns, unavailable, failed) = renderer.gpu_timing.completed();
    assert_eq!(count, renderer.submissions);
    assert!(count > SUBMISSION_SLOTS as u64);
    assert!(total_ns.is_finite() && total_ns > 0.0);
    assert!(longest_ns.is_finite() && longest_ns > 0.0 && longest_ns <= total_ns);
    assert_eq!((unavailable, failed), (0, 0));
    let target = &renderer.targets[&target];
    let pixels = renderer
        .context
        .read_image(&target.image, target.layout)
        .unwrap();
    assert_eq!(
        pixels.len(),
        (target.image.width * target.image.height * 4) as usize
    );
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let at = ((y * target.image.width + x) * 4) as usize;
            assert_eq!(&pixels[at..at + 4], &[0x56, 0x34, 0x12, 0xFF]);
        }
    }
    eprintln!(
        "{}",
        renderer.gpu_timing.report(
            &renderer.context.device,
            renderer.in_flight.len(),
            renderer.frames
        )
    );
}
