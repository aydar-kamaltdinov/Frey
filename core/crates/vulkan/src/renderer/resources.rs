// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Descriptor sets and the upload buffer shared by the draws of one submission.

use super::*;

impl VulkanRenderer {
    /// The current slot's buffer set (set 0): its upload buffer as the constant block (dynamic
    /// offset) and as the vertices; made once per slot use.
    pub(super) fn buffer_set(&mut self) -> Result<vk::DescriptorSet, String> {
        if let Some(set) = self.slot.descriptors.buffer_set {
            return Ok(set);
        }
        let set_layouts = [self.buffer_layout];
        // SAFETY: allocation from our pool (reset when the slot is reused)
        let set = self.slot.descriptors.allocate(
            self.context.vk(),
            &mut self.slot_pools_added,
            |device, pool| unsafe {
                device
                    .allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(pool)
                            .set_layouts(&set_layouts),
                    )
                    .map(|sets| sets[0])
            },
        )?;
        let device = self.context.vk();
        // SAFETY: valid writes into the new set
        let set = unsafe {
            let constant_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.slot.upload.handle())
                .offset(0)
                .range(u64::from(shader::UNIFORM_VECTORS) * 16)];
            let pixel_constant_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.slot.upload.handle())
                .offset(0)
                .range(u64::from(shader::PIXEL_UNIFORM_VECTORS) * 16)];
            let vertex_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.slot.upload.handle())
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let cache_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.vertex_cache_buffer.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            // Cache stays at element zero for the non-array shader interface.
            let cache_info = [cache_info[0], vertex_info[0]];
            let cache_count = 1 + usize::from(self.context.device.indexed_vertex_buffers);
            let trace_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.trace_buffer.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let program_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.programs.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(crate::interpreter::BINDING_PROGRAMS)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&program_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(shader::BINDING_TRACE)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&trace_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(shader::BINDING_VERTEX_CACHE)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&cache_info[..cache_count]),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(shader::BINDING_CONSTANTS)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .buffer_info(&constant_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(shader::BINDING_PIXEL_CONSTANTS)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .buffer_info(&pixel_constant_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(shader::BINDING_VERTICES)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&vertex_info),
            ];
            device.update_descriptor_sets(&writes, &[]);
            set
        };
        self.slot.descriptors.buffer_set = Some(set);
        Ok(set)
    }
    /// Creates a shared descriptor pool for Set 1 texture sets.
    pub(super) fn make_texture_set_pool(device: &ash::Device) -> Result<vk::DescriptorPool, String> {
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(TEXTURE_SET_POOL_SIZE as u32 * TEXTURE_SLOTS)];
        // SAFETY: object creation with valid info
        unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(TEXTURE_SET_POOL_SIZE as u32)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|e| e.to_string())
    }
    /// A texture set (set 1) from the shared persistent pool: `views` with their samplers.
    pub(super) fn make_set(
        &mut self,
        views: &[(vk::ImageView, vk::Sampler); TEXTURE_SLOTS as usize],
    ) -> Result<vk::DescriptorSet, String> {
        if self.texture_sets.len() >= TEXTURE_SET_POOL_SIZE
            || self.texture_sets_generation != self.view_generation
        {
            let reason = if self.texture_sets_generation != self.view_generation {
                0
            } else {
                1
            };
            self.sets_forgotten[reason] += 1;
            let new_pool = Self::make_texture_set_pool(self.context.vk())?;
            let old_pool = std::mem::replace(&mut self.texture_set_pool, new_pool);
            self.garbage.descriptor_pools.push(old_pool);
            self.texture_sets.clear();
            self.texture_sets_generation = self.view_generation;
        }
        self.sets_made += 1;
        let device = self.context.vk();
        let set_layouts = [self.set_layout];
        // SAFETY: allocation from the shared texture set pool (retired via garbage when replaced)
        let set = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.texture_set_pool)
                    .set_layouts(&set_layouts),
            )
        }
        .map_err(|e| e.to_string())?[0];
        let image_infos: [vk::DescriptorImageInfo; TEXTURE_SLOTS as usize] =
            std::array::from_fn(|slot| {
                let (view, sampler) = views[slot];
                vk::DescriptorImageInfo::default()
                    .sampler(sampler)
                    .image_view(view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            });
        let writes: [vk::WriteDescriptorSet; TEXTURE_SLOTS as usize] =
            std::array::from_fn(|slot| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(shader::BINDING_FIRST_TEXTURE + slot as u32)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(std::slice::from_ref(&image_infos[slot]))
            });
        // SAFETY: valid writes into a fresh set
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        Ok(set)
    }
    /// A host-visible transfer buffer of at least `size` bytes, reused when one is spare; it
    /// goes back through the garbage of the submission that used it.
    pub(super) fn pooled_buffer(&mut self, size: u64) -> Result<Buffer, String> {
        let size = pooled_size(size);
        // One of its own size class only: a big buffer taken for a small copy would miss the
        // next big one
        let spare = self
            .buffer_pool
            .iter()
            .position(|buffer| buffer.size == size);
        let uses = self.buffer_class_uses.entry(size).or_default();
        if let Some(index) = spare {
            self.buffer_pool_uses[0] += 1;
            uses[0] += 1;
            let buffer = self.buffer_pool.swap_remove(index);
            self.buffer_pool_bytes = self.buffer_pool_bytes.saturating_sub(buffer.size);
            return Ok(buffer);
        }
        self.buffer_pool_uses[1] += 1;
        uses[1] += 1;
        // Write-backs read GPU results on the CPU
        self.context
            .buffer(
                size,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                true,
            )
            .map_err(|e| e.to_string())
    }
    /// Space in the upload buffer (aligned for the host device); flushes when full.
    pub(super) fn upload(&mut self, bytes: &[u8]) -> Result<u64, String> {
        let offset = self.reserve(bytes.len() as u64)?;
        self.slot.upload.write(offset, bytes);
        Ok(offset)
    }
    /// Zero a fresh upload reservation directly, without a temporary host allocation.
    /// Uses the same flush/restart path as `upload`; no live GPU region is overwritten.
    pub(super) fn upload_zeroed(&mut self, size: usize) -> Result<u64, String> {
        let offset = self.reserve(size as u64)?;
        self.slot.upload.zero(offset, size);
        Ok(offset)
    }
    /// Space in the upload buffer (aligned for the host device) without writing it; flushes when full.
    pub(super) fn reserve(&mut self, size: u64) -> Result<u64, String> {
        self.reserve_with_tail(size, size)
    }
    /// Reserves `advance` bytes in the upload buffer while guaranteeing `tail` bytes remain
    /// before `UPLOAD_BYTES` (for dynamic UBO bindings whose declared range exceeds the
    /// vectors actually written for the current shader).
    pub(super) fn reserve_with_tail(&mut self, advance: u64, tail: u64) -> Result<u64, String> {
        if let Some(offset) = self.slot.upload.try_reserve(advance, tail) {
            return Ok(offset);
        }

        self.flush()?;
        if advance.max(tail) > UPLOAD_BYTES {
            return Err("upload larger than the upload buffer".into());
        }
        // Earlier offsets from this draw belong to the slot just submitted. Retry the entire
        // draw so its bindings all refer to one slot.
        if self.preparing_draw {
            self.restart_draw = true;
            return Err(RESTART_DRAW.into());
        }
        self.slot
            .upload
            .try_reserve(advance, tail)
            .ok_or_else(|| "upload does not fit in a fresh slot".into())
    }
}
