// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! A compute pipeline over storage buffers. Descriptor sets live with
//! the pipeline and name buffers retained until the renderer shuts down.

use ash::vk;

/// Enough sets for one buffer per in-flight slot.
const MAX_SETS: u32 = 16;

/// The part of a buffer a binding names
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Region {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub range: u64,
}

impl Region {
    /// Vulkan guarantees at least 128 MiB per storage descriptor. Overlap
    /// adjacent windows by half, enough for any reservation in an upload slot.
    pub(crate) fn guest(buffer: vk::Buffer, start: u32, end: u32) -> Option<Self> {
        const WINDOW: u64 = 128 << 20;
        let offset = u64::from(start) / (WINDOW / 2) * (WINDOW / 2);
        let whole = u64::from(frey_gpu::bus::PHYSICAL_MASK) + 1;
        let range = WINDOW.min(whole.checked_sub(offset)?);
        (start < end && u64::from(end) <= offset + range).then_some(Self {
            buffer,
            offset,
            range,
        })
    }

    pub(crate) fn whole(buffer: vk::Buffer) -> Self {
        Self {
            buffer,
            offset: 0,
            range: vk::WHOLE_SIZE,
        }
    }
}

pub(crate) struct BufferCompute<const BUFFERS: usize = 1> {
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    max_sets: u32,
    /// The set naming each combination of buffers
    sets: frey_gpu::fast_hash::FastMap<[Region; BUFFERS], vk::DescriptorSet>,
}

impl<const BUFFERS: usize> Default for BufferCompute<BUFFERS> {
    fn default() -> Self {
        Self {
            set_layout: vk::DescriptorSetLayout::null(),
            pool: vk::DescriptorPool::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            max_sets: MAX_SETS,
            sets: Default::default(),
        }
    }
}

impl BufferCompute {
    pub(crate) fn binding(&mut self, device: &ash::Device, buffer: vk::Buffer) -> Option<Binding> {
        self.bindings(device, [Region::whole(buffer)])
    }
}

impl<const BUFFERS: usize> BufferCompute<BUFFERS> {
    pub(crate) fn new(
        device: &ash::Device,
        cache: vk::PipelineCache,
        code: &[u8],
        push_bytes: u32,
    ) -> Option<Self> {
        Self::with_sets(device, cache, code, push_bytes, MAX_SETS)
    }

    /// `new` for up to `max_sets` combinations of buffers
    pub(crate) fn with_sets(
        device: &ash::Device,
        cache: vk::PipelineCache,
        code: &[u8],
        push_bytes: u32,
        max_sets: u32,
    ) -> Option<Self> {
        let mut compute = Self {
            max_sets,
            ..Self::default()
        };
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
            let binding: [_; BUFFERS] = std::array::from_fn(|number| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(number as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            });
            self.set_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),
                None,
            )?;
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(self.max_sets * BUFFERS as u32)];
            self.pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(self.max_sets)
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

    /// The set naming `regions` in the order of the bindings, made the first time
    fn set(
        &mut self,
        device: &ash::Device,
        regions: [Region; BUFFERS],
    ) -> Option<vk::DescriptorSet> {
        if let Some(&set) = self.sets.get(&regions) {
            return Some(set);
        }
        let layouts = [self.set_layout];
        let infos = regions.map(|region| {
            [vk::DescriptorBufferInfo::default()
                .buffer(region.buffer)
                .offset(region.offset)
                .range(region.range)]
        });
        // SAFETY: allocation from our pool; the writes name live buffers
        let set = unsafe {
            let set = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.pool)
                        .set_layouts(&layouts),
                )
                .ok()?[0];
            let writes: [_; BUFFERS] = std::array::from_fn(|number| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(number as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&infos[number])
            });
            device.update_descriptor_sets(&writes, &[]);
            set
        };
        self.sets.insert(regions, set);
        Some(set)
    }

    pub(crate) fn bindings(
        &mut self,
        device: &ash::Device,
        regions: [Region; BUFFERS],
    ) -> Option<Binding> {
        Some(Binding {
            pipeline: self.pipeline,
            layout: self.layout,
            set: self.set(device, regions)?,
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
