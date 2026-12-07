// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Compressed textures (DXT1, DXT2_3, DXT4_5) decoded on the GPU by a compute pass instead of on
//! the GPU thread's CPU: the CPU copies the texture's bytes as the guest holds them (8 times
//! fewer than the RGBA texels); the pass swaps their endianness, untiles and decodes them into
//! the upload buffer, where `VulkanRenderer::texture` copies the texels into the image as before
//! (mip levels made from them as before).
//!
//! On Adreno 830 the CPU decode was 99–103 ms of 174–190 ms of uploads (GoW start.rec), and
//! copying the 163 MiB of RGBA another 50 ms. Env FREY_CPU_TEXTURE_DECODE=1 decodes on the CPU.

use ash::vk;

use frey_gpu::compressed::{FORMAT_DXT1, FORMAT_DXT2_3, FORMAT_DXT4_5, FORMAT_DXT5A};

const SPIRV: &[u8] = include_bytes!("texture_decode/decode.spv");

/// Invocations of a work group: one block each (`decode.comp`)
const GROUP: u32 = 64;

/// Upload buffers with a descriptor set at most (the slots in flight)
const MAX_SETS: u32 = 16;

#[derive(Default)]
pub(crate) struct TextureDecoder {
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    /// The set naming each upload buffer
    sets: frey_gpu::fast_hash::FastMap<vk::Buffer, vk::DescriptorSet>,
}

/// One decode pass: word offsets in the upload buffer and the level's size (`decode.comp`)
#[derive(Clone, Copy)]
pub(crate) struct Pass {
    pub source_word: u32,
    pub target_word: u32,
    pub blocks_x: u32,
    pub blocks_y: u32,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub swizzle: u32,
    pub tiled: bool,
    pub tail: (u32, u32),
    pub pitch_blocks: u32,
    pub endian: u32,
    /// Words of the texture's bytes from `source_word`
    pub words: u32,
    /// Blocks only (swapped, untiled, in row order) for a native BC image, not texels
    pub blocks_only: bool,
}

/// Bytes of the push constants (`decode.comp`)
const PUSH_BYTES: u32 = 15 * 4;

impl TextureDecoder {
    /// Whether textures of `format` are decoded here
    pub(crate) fn decodes(format: u32) -> bool {
        matches!(format, FORMAT_DXT1 | FORMAT_DXT2_3 | FORMAT_DXT4_5)
    }

    /// None when FREY_CPU_TEXTURE_DECODE=1 or the pass cannot be made
    pub(crate) fn new(device: &ash::Device, cache: vk::PipelineCache) -> Option<Self> {
        if std::env::var_os("FREY_CPU_TEXTURE_DECODE").is_some_and(|v| v == "1") {
            return None;
        }
        let mut decoder = Self::default();
        if decoder.initialize(device, cache).is_err() {
            // None of these handles have been used by any submission yet.
            decoder.destroy(device);
            return None;
        }
        Some(decoder)
    }

    /// Each successful step stores its handle immediately so the caller can free it if a
    /// later step fails. Uncreated handles are null.
    fn initialize(
        &mut self,
        device: &ash::Device,
        cache: vk::PipelineCache,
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
                .size(PUSH_BYTES)];
            let layouts = [self.set_layout];
            self.layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&push),
                None,
            )?;
            let code: Vec<u32> = SPIRV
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

    /// The set naming `buffer` (an upload buffer), made the first time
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

    /// Encodes a Pass into its 15-word (60-byte) push-constant payload on the stack.
    fn push_bytes(pass: Pass) -> [u8; PUSH_BYTES as usize] {
        // In blocks_only mode (`decode.comp` p.mode == 1), the shader only distinguishes
        // 8-byte blocks (p.format == FORMAT_DXT1) from 16-byte blocks (all other formats).
        let shader_format = if pass.blocks_only && pass.format == FORMAT_DXT5A {
            FORMAT_DXT1
        } else {
            pass.format
        };
        let push: [u32; 15] = [
            pass.source_word,
            pass.target_word,
            pass.blocks_x,
            pass.blocks_y,
            pass.width,
            pass.height,
            shader_format,
            pass.swizzle,
            pass.tiled as u32,
            pass.tail.0,
            pass.tail.1,
            pass.pitch_blocks,
            pass.endian,
            pass.words,
            pass.blocks_only as u32,
        ];
        let mut bytes = [0u8; PUSH_BYTES as usize];
        for (dst, word) in bytes.chunks_exact_mut(4).zip(push) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    /// What the recording thread needs to record `pass` over `buffer`: the decode, then its
    /// texels made visible to the copy into the image
    pub(crate) fn prepare(
        &mut self,
        device: &ash::Device,
        buffer: vk::Buffer,
        pass: Pass,
    ) -> Option<impl FnOnce(&ash::Device, vk::CommandBuffer) + Send + 'static> {
        let set = self.set(device, buffer)?;
        let (pipeline, layout) = (self.pipeline, self.layout);
        let bytes = Self::push_bytes(pass);
        let groups = (pass.blocks_x * pass.blocks_y).div_ceil(GROUP);
        Some(move |device: &ash::Device, command: vk::CommandBuffer| {
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            // SAFETY: outside any rendering pass; the buffer lives until the submission ends;
            // the blocks were written by the host before the submission
            unsafe {
                device.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, pipeline);
                device.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::COMPUTE,
                    layout,
                    0,
                    &[set],
                    &[],
                );
                device.cmd_push_constants(
                    command,
                    layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &bytes,
                );
                device.cmd_dispatch(command, groups, 1, 1);
                device.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }
        })
    }

    /// Batches multiple decode passes over the same `buffer` with a single pipeline/descriptor
    /// bind and a single COMPUTE_SHADER → TRANSFER barrier at the end.
    pub(crate) fn prepare_batch(
        &mut self,
        device: &ash::Device,
        buffer: vk::Buffer,
        passes: Vec<Pass>,
    ) -> Option<impl FnOnce(&ash::Device, vk::CommandBuffer) + Send + 'static> {
        if passes.is_empty() {
            return None;
        }
        let set = self.set(device, buffer)?;
        let (pipeline, layout) = (self.pipeline, self.layout);
        Some(move |device: &ash::Device, command: vk::CommandBuffer| {
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            // SAFETY: outside any rendering pass; the buffer lives until the submission ends;
            // each pass writes to a disjoint target region in `buffer`
            unsafe {
                device.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, pipeline);
                device.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::COMPUTE,
                    layout,
                    0,
                    &[set],
                    &[],
                );
                for pass in passes {
                    let bytes = Self::push_bytes(pass);
                    let groups = (pass.blocks_x * pass.blocks_y).div_ceil(GROUP);
                    device.cmd_push_constants(
                        command,
                        layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        &bytes,
                    );
                    device.cmd_dispatch(command, groups, 1, 1);
                }
                device.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Context;

    #[test]
    #[ignore = "requires an available headless Vulkan device with compute"]
    fn compute_decoder_uploads_a_solid_bc1_block() {
        const SOURCE_BYTES: u64 = 8;
        const TEXEL_BYTES: u64 = 16 * 4;
        let context = Context::new().expect("headless Vulkan required");
        let mut decoder = TextureDecoder::new(context.vk(), vk::PipelineCache::null())
            .expect("texture compute pipeline required");
        let upload = context
            .buffer(
                SOURCE_BYTES + TEXEL_BYTES,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                true,
            )
            .unwrap();
        let readback = context
            .buffer(TEXEL_BYTES, vk::BufferUsageFlags::TRANSFER_DST, true)
            .unwrap();
        // SAFETY: an unused coherent host mapping. A solid red BC1 block uses selector zero
        // for every pixel and places RGB565 red in the first endpoint.
        unsafe {
            std::slice::from_raw_parts_mut(upload.mapped.unwrap(), SOURCE_BYTES as usize)
                .copy_from_slice(&[0, 0xf8, 0, 0, 0, 0, 0, 0]);
        }
        let decode = decoder
            .prepare(
                context.vk(),
                upload.buffer,
                Pass {
                    source_word: 0,
                    target_word: (SOURCE_BYTES / 4) as u32,
                    blocks_x: 1,
                    blocks_y: 1,
                    width: 4,
                    height: 4,
                    format: FORMAT_DXT1,
                    swizzle: 0x688, // X, Y, Z, W
                    tiled: false,
                    tail: (0, 0),
                    pitch_blocks: 1,
                    endian: 0,
                    words: (SOURCE_BYTES / 4) as u32,
                    blocks_only: false,
                },
            )
            .expect("descriptor allocation");
        context
            .submit_and_wait(|device, command| {
                decode(device, command);
                let copy = vk::BufferCopy::default()
                    .src_offset(SOURCE_BYTES)
                    .size(TEXEL_BYTES);
                let to_host = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                // SAFETY: decode's barrier makes the texels available to this transfer.
                unsafe {
                    device.cmd_copy_buffer(command, upload.buffer, readback.buffer, &[copy]);
                    device.cmd_pipeline_barrier(
                        command,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[to_host],
                        &[],
                        &[],
                    );
                }
            })
            .unwrap();
        // SAFETY: the transfer finished and the coherent buffer belongs to this test.
        let texels =
            unsafe { std::slice::from_raw_parts(readback.mapped.unwrap(), TEXEL_BYTES as usize) };
        assert!(texels
            .chunks_exact(4)
            .all(|pixel| pixel == [255, 0, 0, 255]));
        decoder.destroy(context.vk());
        context.destroy_buffer(&readback);
        context.destroy_buffer(&upload);
    }
}
