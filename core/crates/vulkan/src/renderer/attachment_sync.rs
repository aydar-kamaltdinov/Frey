// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Dependencies between dynamic rendering instances that keep an attachment's layout.
//! Rendering instances have no implicit external dependencies, including across submits.
//! https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdEndRendering.html

use ash::vk;

#[derive(Default)]
pub(super) struct AttachmentStore(bool);

impl AttachmentStore {
    pub(super) fn pending(stored: bool) -> Self {
        Self(stored)
    }

    /// The layout transition already orders accesses to the image.
    pub(super) fn layout_changed(&mut self) {
        self.0 = false;
    }

    /// The next instance stores; its load or clear must follow any previous store.
    pub(super) fn rendering(
        &mut self,
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        layout: vk::ImageLayout,
        loads: bool,
    ) -> Option<Dependency> {
        std::mem::replace(&mut self.0, true).then_some(Dependency {
            image,
            aspect,
            layout,
            loads,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Dependency {
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    layout: vk::ImageLayout,
    loads: bool,
}

impl Dependency {
    fn barrier(self) -> vk::ImageMemoryBarrier2<'static> {
        let (stages, read, write) =
            crate::context::layout_scope(self.layout).expect("attachment layout");
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(stages)
            .src_access_mask(write)
            .dst_stage_mask(stages)
            .dst_access_mask(if self.loads { read | write } else { write })
            .old_layout(self.layout)
            .new_layout(self.layout)
            .image(self.image)
            .subresource_range(crate::context::range(self.aspect))
    }
}

pub(super) fn record<const N: usize>(
    device: &ash::Device,
    command: vk::CommandBuffer,
    dependencies: &[Option<Dependency>; N],
) {
    let mut barriers = [vk::ImageMemoryBarrier2::default(); N];
    let mut count = 0;
    for dependency in dependencies.iter().flatten() {
        barriers[count] = dependency.barrier();
        count += 1;
    }
    if count != 0 {
        record_barriers(device, command, &barriers[..count]);
    }
}

fn record_barriers(
    device: &ash::Device,
    command: vk::CommandBuffer,
    barriers: &[vk::ImageMemoryBarrier2<'_>],
) {
    // SAFETY: outside rendering, with live images in the named layouts.
    unsafe {
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().image_memory_barriers(barriers),
        );
    }
}

const RESOLVE_STAGE: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
const RESOLVE_READ: vk::AccessFlags2 = vk::AccessFlags2::COLOR_ATTACHMENT_READ;
const RESOLVE_WRITE: vk::AccessFlags2 = vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;

pub(super) struct DepthResolveSource {
    pub image: vk::Image,
    pub previous_layout: vk::ImageLayout,
    pub store: Option<Dependency>,
}

impl DepthResolveSource {
    fn barrier(self) -> Option<vk::ImageMemoryBarrier2<'static>> {
        let depth_layout = super::DEPTH_LAYOUT;
        let previous = self.previous_layout;
        let barrier = if previous == depth_layout {
            self.store?.barrier()
        } else {
            let (src_stages, _, src_writes) =
                crate::context::layout_scope(previous).expect("depth source layout");
            let (dst_stages, dst_reads, dst_writes) =
                crate::context::layout_scope(depth_layout).expect("attachment layout");
            vk::ImageMemoryBarrier2::default()
                .old_layout(previous)
                .new_layout(depth_layout)
                .src_stage_mask(src_stages)
                .src_access_mask(src_writes)
                .dst_stage_mask(dst_stages)
                .dst_access_mask(dst_reads | dst_writes)
                .image(self.image)
                .subresource_range(crate::context::range(super::DEPTH_STENCIL))
        };
        Some(
            barrier
                .dst_stage_mask(barrier.dst_stage_mask | RESOLVE_STAGE)
                .dst_access_mask(barrier.dst_access_mask | RESOLVE_READ),
        )
    }
}

/// Fixed-function multisample resolves use color attachment access even for depth/stencil.
/// https://docs.vulkan.org/spec/latest/chapters/renderpass.html#renderpass-resolve-operations
fn depth_resolve_destination(
    image: vk::Image,
    other: vk::ImageLayout,
    before: bool,
) -> vk::ImageMemoryBarrier2<'static> {
    let (stages, reads, writes) = if before && other == super::DEPTH_LAYOUT {
        (RESOLVE_STAGE, RESOLVE_READ, RESOLVE_WRITE)
    } else {
        crate::context::layout_scope(other).expect("depth resolve layout")
    };
    let barrier = vk::ImageMemoryBarrier2::default()
        .image(image)
        .subresource_range(crate::context::range(super::DEPTH_STENCIL));
    if before {
        barrier
            .old_layout(other)
            .new_layout(super::DEPTH_LAYOUT)
            .src_stage_mask(stages)
            .src_access_mask(writes)
            .dst_stage_mask(RESOLVE_STAGE)
            .dst_access_mask(RESOLVE_READ | RESOLVE_WRITE)
    } else {
        barrier
            .old_layout(super::DEPTH_LAYOUT)
            .new_layout(other)
            .src_stage_mask(RESOLVE_STAGE)
            .src_access_mask(RESOLVE_WRITE)
            .dst_stage_mask(stages)
            .dst_access_mask(reads | writes)
    }
}

pub(super) fn begin_depth_resolve(
    device: &ash::Device,
    command: vk::CommandBuffer,
    source: DepthResolveSource,
    destination: vk::Image,
    previous_layout: vk::ImageLayout,
) {
    let destination = depth_resolve_destination(destination, previous_layout, true);
    if let Some(source) = source.barrier() {
        record_barriers(device, command, &[source, destination]);
    } else {
        record_barriers(device, command, &[destination]);
    }
}

pub(super) fn end_depth_resolve(
    device: &ash::Device,
    command: vk::CommandBuffer,
    image: vk::Image,
    final_layout: vk::ImageLayout,
) {
    let barrier = depth_resolve_destination(image, final_layout, false);
    record_barriers(device, command, &[barrier]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn orders_a_load_and_a_clear_after_previous_stores_in_the_same_layout() {
        use vk::{AccessFlags2 as A, ImageAspectFlags as I, PipelineStageFlags2 as S};
        let color = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        let depth = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        let image = vk::Image::from_raw(1);
        let mut new_color = AttachmentStore::default();
        assert!(new_color.rendering(image, I::COLOR, color, true).is_none());
        let load = new_color
            .rendering(image, I::COLOR, color, true)
            .unwrap()
            .barrier();
        assert_eq!(load.old_layout, color);
        assert_eq!(load.new_layout, color);
        assert_eq!(load.image, image);
        assert_eq!(load.src_stage_mask, S::COLOR_ATTACHMENT_OUTPUT);
        assert_eq!(load.dst_stage_mask, S::COLOR_ATTACHMENT_OUTPUT);
        assert_eq!(load.src_access_mask, A::COLOR_ATTACHMENT_WRITE);
        assert_eq!(
            load.dst_access_mask,
            A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE
        );

        let mut cleared_depth = AttachmentStore::pending(true);
        let clear = cleared_depth
            .rendering(image, I::DEPTH | I::STENCIL, depth, false)
            .unwrap()
            .barrier();
        let tests = S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
        assert_eq!(clear.src_stage_mask, tests);
        assert_eq!(clear.dst_stage_mask, tests);
        assert_eq!(clear.src_access_mask, A::DEPTH_STENCIL_ATTACHMENT_WRITE);
        assert_eq!(clear.dst_access_mask, A::DEPTH_STENCIL_ATTACHMENT_WRITE);
        assert_eq!(clear.subresource_range.aspect_mask, I::DEPTH | I::STENCIL);
        cleared_depth.layout_changed();
        assert!(cleared_depth
            .rendering(image, I::DEPTH | I::STENCIL, depth, true)
            .is_none());
    }

    #[test]
    fn depth_resolve_publishes_color_stage_writes_before_transfer() {
        let image = vk::Image::from_raw(1);
        let transfer = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        let before = depth_resolve_destination(image, transfer, true);
        assert_eq!(before.dst_stage_mask, RESOLVE_STAGE);
        assert_eq!(before.dst_access_mask, RESOLVE_READ | RESOLVE_WRITE);
        assert_eq!(
            before.subresource_range.aspect_mask,
            super::super::DEPTH_STENCIL
        );
        let after = depth_resolve_destination(image, transfer, false);
        assert_eq!(after.src_stage_mask, RESOLVE_STAGE);
        assert_eq!(after.src_access_mask, RESOLVE_WRITE);
        assert_eq!(after.dst_stage_mask, vk::PipelineStageFlags2::ALL_TRANSFER);
        assert_eq!(after.dst_access_mask, vk::AccessFlags2::TRANSFER_READ);
        let again = depth_resolve_destination(image, super::super::DEPTH_LAYOUT, true);
        assert_eq!(again.src_access_mask, RESOLVE_WRITE);
        assert_eq!(again.old_layout, again.new_layout);
        let kept = depth_resolve_destination(image, super::super::DEPTH_LAYOUT, false);
        assert_eq!(kept.src_access_mask, RESOLVE_WRITE);
        assert!(kept
            .dst_access_mask
            .contains(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ));
        assert_eq!(kept.old_layout, kept.new_layout);
    }

    #[test]
    fn depth_resolve_source_transition_includes_the_resolve_read() {
        let image = vk::Image::from_raw(1);
        let transfer = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        let barrier = DepthResolveSource {
            image,
            previous_layout: transfer,
            store: None,
        }
        .barrier()
        .unwrap();
        assert_eq!(barrier.old_layout, transfer);
        assert_eq!(barrier.new_layout, super::super::DEPTH_LAYOUT);
        assert_eq!(barrier.src_access_mask, vk::AccessFlags2::TRANSFER_WRITE);
        assert!(barrier.dst_stage_mask.contains(RESOLVE_STAGE));
        assert!(barrier.dst_access_mask.contains(RESOLVE_READ));
        assert!(barrier
            .dst_access_mask
            .contains(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ));
    }
}
