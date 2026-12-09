// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Descriptor pools and cached bindings of one Vulkan submission slot. Once a slot submits,
//! none of its pools can reset or be destroyed until its fence signals. Slots with a queued
//! reset stay out of use until the pool-reset thread returns its ticket.

use ash::vk;
use frey_gpu::fast_hash::FastMap;

const SETS_KEPT: usize = 512;
const SLOT_POOL_SETS: u32 = 1024;
const SLOT_USES_KEPT: u32 = 256;

/// Copy sets bind a single view. Depth packing sets also name a stencil view and a different
/// layout. Keep both the layout family and all bound views in the key.
#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub(crate) enum ImageBindings {
    Copy(vk::ImageView),
    Depth {
        depth: vk::ImageView,
        stencil: vk::ImageView,
    },
    /// An EDRAM load's colour source (`edram_transfer`)
    EdramColour(vk::ImageView),
    /// An EDRAM load's depth source
    EdramDepth {
        depth: vk::ImageView,
        stencil: vk::ImageView,
    },
}

/// Indices match the renderer's descriptor reset counters.
pub(crate) enum ResetReason {
    ViewsDestroyed = 0,
    TooManyCached = 1,
    ReuseLimit = 2,
    PoolFull = 3,
}

#[derive(Default)]
pub(crate) struct SlotDescriptors {
    pool: vk::DescriptorPool,
    /// Earlier pools from this slot recording. Their sets still appear in recorded draws.
    full_pools: Vec<vk::DescriptorPool>,
    images: FastMap<ImageBindings, vk::DescriptorSet>,
    /// Set 0 names buffers owned by this submission slot.
    pub(crate) buffer_set: Option<vk::DescriptorSet>,
    view_generation: u64,
    uses_since_reset: u32,
}

impl SlotDescriptors {
    pub(crate) fn new(device: &ash::Device) -> Result<Self, String> {
        Ok(Self {
            pool: Self::make_pool(device)?,
            ..Self::default()
        })
    }

    fn make_pool(device: &ash::Device) -> Result<vk::DescriptorPool, String> {
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                .descriptor_count(4096),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(5 * 1024),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1024 * 4),
        ];
        // SAFETY: object creation with valid infos
        unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(SLOT_POOL_SETS)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|e| e.to_string())
    }

    pub(crate) fn allocate(
        &mut self,
        device: &ash::Device,
        pools_added: &mut u64,
        make: impl Fn(&ash::Device, vk::DescriptorPool) -> Result<vk::DescriptorSet, vk::Result>,
    ) -> Result<vk::DescriptorSet, String> {
        match make(device, self.pool) {
            Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) => {
                let fresh = Self::make_pool(device)?;
                self.full_pools
                    .push(std::mem::replace(&mut self.pool, fresh));
                *pools_added += 1;
                make(device, self.pool).map_err(|error| error.to_string())
            }
            result => result.map_err(|error| error.to_string()),
        }
    }

    pub(crate) fn image_set(
        &mut self,
        device: &ash::Device,
        pools_added: &mut u64,
        bindings: ImageBindings,
        make: impl Fn(&ash::Device, vk::DescriptorPool) -> Result<vk::DescriptorSet, vk::Result>,
    ) -> Result<vk::DescriptorSet, String> {
        if let Some(&set) = self.images.get(&bindings) {
            return Ok(set);
        }
        let set = self.allocate(device, pools_added, make)?;
        self.images.insert(bindings, set);
        Ok(set)
    }

    /// While recording, forget sets mentioning destroyed views. Prior recorded draws may
    /// still hold their sets, so the pool itself stays alive.
    pub(crate) fn invalidate_views(&mut self, generation: u64) {
        self.view_generation = generation;
        self.images.clear();
    }

    fn reset_reason(&self, generation: u64) -> Option<ResetReason> {
        if self.view_generation != generation {
            Some(ResetReason::ViewsDestroyed)
        } else if !self.full_pools.is_empty() {
            Some(ResetReason::PoolFull)
        } else if self.images.len() > SETS_KEPT {
            Some(ResetReason::TooManyCached)
        } else if self.uses_since_reset >= SLOT_USES_KEPT {
            Some(ResetReason::ReuseLimit)
        } else {
            None
        }
    }

    fn forget_sets(&mut self, generation: u64) {
        self.invalidate_views(generation);
        self.buffer_set = None;
        self.uses_since_reset = 0;
    }

    /// Destroys exhausted pools and hands off the active pool if it needs an asynchronous reset.
    pub(crate) fn retire(
        &mut self,
        device: &ash::Device,
        generation: u64,
    ) -> Option<(ResetReason, vk::DescriptorPool)> {
        let reset = self.reset_reason(generation);
        if reset.is_some() {
            self.forget_sets(generation);
        }
        for pool in self.full_pools.drain(..) {
            // SAFETY: the fence has signaled, and no cached set from these pools survives.
            unsafe { device.destroy_descriptor_pool(pool, None) };
        }
        reset.map(|reason| (reason, self.pool))
    }

    /// After the asynchronous reset ticket returns, recheck views destroyed while waiting.
    pub(crate) fn start_recording(
        &mut self,
        device: &ash::Device,
        generation: u64,
    ) -> Result<Option<ResetReason>, vk::Result> {
        let reset = self.reset_reason(generation);
        if reset.is_some() {
            // SAFETY: prior recording finished, including any asynchronous pool reset.
            unsafe {
                device.reset_descriptor_pool(self.pool, vk::DescriptorPoolResetFlags::empty())?
            };
            self.forget_sets(generation);
        }
        self.uses_since_reset += 1;
        Ok(reset)
    }

    pub(crate) fn destroy(self, device: &ash::Device) {
        // SAFETY: both GPU recording and pool reset have stopped.
        unsafe {
            device.destroy_descriptor_pool(self.pool, None);
            for pool in self.full_pools {
                device.destroy_descriptor_pool(pool, None);
            }
        }
    }
}
