// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Execute two test vertex shaders with identical inputs and read their raw exports.

use super::*;
use crate::{context::Context, interpreter};
use ash::vk;

pub(super) fn exports<'a>(
    programs: [Translated; 2],
    inputs: impl IntoIterator<Item = &'a [u32]>,
) -> Option<Vec<[[u32; 4]; 2]>> {
    let context = Context::new().expect("headless Vulkan required");
    let device = context.vk();
    // SAFETY: features queried from this context's physical device. Device creation enables
    // vertex stores when supported. The test uses this optional feature only for readback.
    let supported = unsafe {
        context
            .device
            .instance
            .get_physical_device_features(context.device.physical)
    };
    if supported.vertex_pipeline_stores_and_atomics == 0 {
        eprintln!(
            "vertex storage writes unavailable on {}",
            context.device.name
        );
        return None;
    }
    let mut results = Vec::new();
    let uniform = context
        .buffer(
            UNIFORM_VECTORS as u64 * 16,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            true,
        )
        .unwrap();
    let output = context
        .buffer(
            u64::from(MEMEXPORT_RECORD_WORDS) * 4,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            true,
        )
        .unwrap();
    // SAFETY: both mapped buffers outlive the pipelines/submissions. Each submission uploads
    // its constants, records exactly one vertex, and completes before the host reads/writes.
    unsafe {
        let bindings = [
            (
                BINDING_CONSTANTS,
                vk::DescriptorType::UNIFORM_BUFFER,
                &uniform,
            ),
            (
                BINDING_VERTICES,
                vk::DescriptorType::STORAGE_BUFFER,
                &output,
            ),
        ];
        let set_bindings = bindings.map(|(binding, kind, _)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(kind)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX)
        });
        let set_layout = device
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&set_bindings),
                None,
            )
            .unwrap();
        let layouts = [set_layout];
        let sizes = bindings.map(|(_, kind, _)| {
            vk::DescriptorPoolSize::default()
                .ty(kind)
                .descriptor_count(1)
        });
        let pool = device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
            .unwrap();
        let sets = device
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )
            .unwrap();
        let buffers = bindings.map(|(_, _, buffer)| {
            [vk::DescriptorBufferInfo::default()
                .buffer(buffer.buffer)
                .range(buffer.size)]
        });
        let writes = std::array::from_fn::<_, 2, _>(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(sets[0])
                .dst_binding(bindings[i].0)
                .descriptor_type(bindings[i].1)
                .buffer_info(&buffers[i])
        });
        device.update_descriptor_sets(&writes, &[]);
        let stages = vk::ShaderStageFlags::VERTEX;
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(stages)
            .size(interpreter::PUSH_BYTES)];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&ranges),
                None,
            )
            .unwrap();
        let extent = vk::Extent2D {
            width: 1,
            height: 1,
        };
        let pipelines = programs.each_ref().map(|program| {
            let module = device
                .create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&program.spirv),
                    None,
                )
                .unwrap();
            let stages = [vk::PipelineShaderStageCreateInfo::default()
                .stage(stages)
                .module(module)
                .name(c"main")];
            let mut rendering = vk::PipelineRenderingCreateInfo::default();
            let vertices = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::POINT_LIST);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .rasterizer_discard_enable(true)
                .line_width(1.0);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertices)
                .input_assembly_state(&assembly)
                .rasterization_state(&raster)
                .layout(layout)
                .push_next(&mut rendering);
            let pipeline = device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
                .unwrap()[0];
            device.destroy_shader_module(module, None);
            pipeline
        });
        for words in inputs {
            assert!(words.len() <= UNIFORM_VECTORS as usize * 4);
            uniform
                .mapped
                .unwrap()
                .cast::<u32>()
                .copy_from_nonoverlapping(words.as_ptr(), words.len());
            let result = std::array::from_fn::<_, 2, _>(|i| {
                let output_ptr = output.mapped.unwrap().cast::<u32>();
                output_ptr.write_bytes(0xff, MEMEXPORT_RECORD_WORDS as usize);
                let push = [0u8; interpreter::PUSH_BYTES as usize];
                context
                    .submit_and_wait(|device, command| {
                        device.cmd_begin_rendering(
                            command,
                            &vk::RenderingInfo::default()
                                .layer_count(1)
                                .render_area(vk::Rect2D::default().extent(extent)),
                        );
                        device.cmd_bind_pipeline(
                            command,
                            vk::PipelineBindPoint::GRAPHICS,
                            pipelines[i],
                        );
                        device.cmd_bind_descriptor_sets(
                            command,
                            vk::PipelineBindPoint::GRAPHICS,
                            layout,
                            0,
                            &sets,
                            &[],
                        );
                        device.cmd_push_constants(command, layout, stages, 0, &push);
                        device.cmd_draw(command, 1, 1, 0, 0);
                        device.cmd_end_rendering(command);
                        let dependency = [vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::VERTEX_SHADER)
                            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                        device.cmd_pipeline_barrier2(
                            command,
                            &vk::DependencyInfo::default().memory_barriers(&dependency),
                        );
                    })
                    .unwrap();
                output_ptr.add(4).cast::<[u32; 4]>().read()
            });
            results.push(result);
        }
        for pipeline in pipelines {
            device.destroy_pipeline(pipeline, None);
        }
        device.destroy_pipeline_layout(layout, None);
        device.destroy_descriptor_pool(pool, None);
        device.destroy_descriptor_set_layout(set_layout, None);
    }
    context.destroy_buffer(&output);
    context.destroy_buffer(&uniform);
    Some(results)
}
