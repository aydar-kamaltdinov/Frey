// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! A compute pipeline over one storage buffer. Descriptor sets live with
//! the pipeline and name buffers retained until the renderer shuts down.

use ash::vk;

/// Enough sets for one buffer per in-flight slot.
const MAX_SETS: u32 = 16;

#[derive(Default)]
pub(crate) struct BufferCompute {
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    /// The set naming each buffer
    sets: frey_gpu::fast_hash::FastMap<vk::Buffer, vk::DescriptorSet>,
}

impl BufferCompute {
    pub(crate) fn new(
        device: &ash::Device,
        cache: vk::PipelineCache,
        code: &[u8],
        push_bytes: u32,
    ) -> Option<Self> {
        let mut compute = Self::default();
        if compute.initialize(device, cache, code, push_bytes).is_err() {
            // None of these handles have been used by any submission yet.
            compute.destroy(device);
            return None;
        }
        Some(compute)
    }

    /// Each successful step stores its handle immediately so the caller can free it if a
    /// later step fails. Uncreated handles are null.
    fn initialize(
        &mut self,
        device: &ash::Device,
        cache: vk::PipelineCache,
        spirv: &[u8],
        push_bytes: u32,
    ) -> Result<(), vk::Result> {
        // SAFETY: each object is created with valid infos referencing live handles.
        unsafe {
            let binding = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)];
            self.set_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),
                None,
            )?;
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(MAX_SETS)];
            self.pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(MAX_SETS)
                    .pool_sizes(&sizes),
                None,
            )?;
            let push = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(push_bytes)];
            let layouts = [self.set_layout];
            self.layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&push),
                None,
            )?;
            let code: Vec<u32> = spirv
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let module = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.layout);
            let result = device.create_compute_pipelines(cache, &[info], None);
            // Vulkan permits destroying the module as soon as pipeline creation returns.
            device.destroy_shader_module(module, None);
            match result {
                Ok(pipelines) => {
                    self.pipeline = pipelines[0];
                    Ok(())
                }
                Err((pipelines, error)) => {
                    // Vulkan requires releasing any successful elements of a failed call.
                    for pipeline in pipelines {
                        if pipeline != vk::Pipeline::null() {
                            device.destroy_pipeline(pipeline, None);
                        }
                    }
                    Err(error)
                }
            }
        }
    }

    /// The set naming `buffer`, made the first time
    fn set(&mut self, device: &ash::Device, buffer: vk::Buffer) -> Option<vk::DescriptorSet> {
        if let Some(&set) = self.sets.get(&buffer) {
            return Some(set);
        }
        let layouts = [self.set_layout];
        // SAFETY: allocation from our pool; the write names a live buffer
        let set = unsafe {
            let set = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.pool)
                        .set_layouts(&layouts),
                )
                .ok()?[0];
            let info = [vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info);
            device.update_descriptor_sets(&[write], &[]);
            set
        };
        self.sets.insert(buffer, set);
        Some(set)
    }

    pub(crate) fn binding(&mut self, device: &ash::Device, buffer: vk::Buffer) -> Option<Binding> {
        Some(Binding {
            pipeline: self.pipeline,
            layout: self.layout,
            set: self.set(device, buffer)?,
        })
    }

    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: handles are null or owned here. They were either never submitted or the
        // renderer has already waited for every submission that uses them.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

pub(crate) struct Binding {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSet,
}

impl Binding {
    /// SAFETY: outside rendering, while the pipeline and its buffer are live.
    pub(crate) unsafe fn bind(
        &self,
        device: &ash::Device,
        command: vk::CommandBuffer,
    ) -> vk::PipelineLayout {
        unsafe {
            device.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
        }
        self.layout
    }
}
