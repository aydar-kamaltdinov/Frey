// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Texture bindings shared by descriptor sets and push descriptors.

use std::sync::Arc;

use ash::vk;

use crate::device::Device;
use crate::shader::{BINDING_FIRST_TEXTURE, TEXTURE_BINDINGS};

const SLOTS: usize = TEXTURE_BINDINGS as usize;
pub(crate) type TextureViews = [(vk::ImageView, vk::Sampler); SLOTS];

/// Keep the default draw command small. Only push descriptors need the full
/// array, shared between cached draws and the recording thread.
#[derive(Clone, PartialEq, Eq)]
pub(crate) enum DrawTextures {
    Set(vk::DescriptorSet),
    Push(Arc<TextureViews>),
}

/// Keep the image infos alive while the driver consumes their pointers.
pub(crate) fn with_writes(
    views: &TextureViews,
    set: vk::DescriptorSet,
    apply: impl FnOnce(&[vk::WriteDescriptorSet<'_>]),
) {
    let images = views.map(|(view, sampler)| {
        vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
    });
    let writes: [_; SLOTS] = std::array::from_fn(|slot| {
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(BINDING_FIRST_TEXTURE + slot as u32)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&images[slot]))
    });
    apply(&writes);
}

impl DrawTextures {
    /// The caller records a graphics draw with live views and a compatible layout.
    pub(crate) unsafe fn bind(
        &self,
        device: &Device,
        command: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        index: u32,
    ) {
        let graphics = vk::PipelineBindPoint::GRAPHICS;
        match self {
            Self::Set(set) => unsafe {
                device.device.cmd_bind_descriptor_sets(
                    command,
                    graphics,
                    layout,
                    index,
                    &[*set],
                    &[],
                );
            },
            Self::Push(views) => {
                let push = device
                    .push_descriptor
                    .as_ref()
                    .expect("push descriptors enabled");
                with_writes(views, vk::DescriptorSet::null(), |writes| unsafe {
                    push.cmd_push_descriptor_set(command, graphics, layout, index, writes);
                });
            }
        }
    }
}

#[test]
fn push_and_allocated_sets_use_the_same_slot_order() {
    use ash::vk::Handle;

    let views = std::array::from_fn(|i| {
        (
            vk::ImageView::from_raw(i as u64 + 1),
            vk::Sampler::from_raw(100 + i as u64),
        )
    });
    for set in [vk::DescriptorSet::null(), vk::DescriptorSet::from_raw(1)] {
        with_writes(&views, set, |writes| {
            assert_eq!(writes.len(), views.len());
            for (slot, write) in writes.iter().enumerate() {
                assert_eq!(write.dst_set, set);
                assert_eq!(write.dst_binding, BINDING_FIRST_TEXTURE + slot as u32);
                assert_eq!(write.descriptor_count, 1);
                // SAFETY: with_writes owns all image infos for this callback.
                let info = unsafe { &*write.p_image_info };
                assert_eq!((info.image_view, info.sampler), views[slot]);
            }
        });
    }
}
