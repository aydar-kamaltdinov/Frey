// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! A device comes up, a pipeline built from our SPIR-V builder draws into an image, and the
//! pixels come back: the base the renderer stands on (MoltenVK on macOS).

use ash::vk;

use crate::context::{barrier, Context};
use crate::spirv::{op, value, Module};

/// A full-screen triangle from gl_VertexIndex: (-1,-1), (3,-1), (-1,3).
fn fullscreen_vertex_shader() -> Vec<u32> {
    let mut m = Module::new();
    let void = m.void();
    let function_type = m.function_type(void);
    let int = m.int();
    let float = m.float();
    let vec4 = m.vector(float, 4);
    let input_int = m.pointer(value::STORAGE_INPUT, int);
    let output_vec4 = m.pointer(value::STORAGE_OUTPUT, vec4);
    let index = m.global(input_int, value::STORAGE_INPUT);
    m.decorate(
        index,
        value::DECORATION_BUILT_IN,
        &[value::BUILT_IN_VERTEX_INDEX],
    );
    let position = m.global(output_vec4, value::STORAGE_OUTPUT);
    m.decorate(
        position,
        value::DECORATION_BUILT_IN,
        &[value::BUILT_IN_POSITION],
    );
    let main = m.id();
    m.entry_point(
        value::EXECUTION_MODEL_VERTEX,
        main,
        "main",
        &[index, position],
    );
    m.code(
        op::FUNCTION,
        &[void, main, value::FUNCTION_CONTROL_NONE, function_type],
    );
    let label = m.id();
    m.code(op::LABEL, &[label]);
    let i = m.compute(op::LOAD, int, &[index]);
    let one = m.int_constant(1);
    let two = m.int_constant(2);
    let shifted = m.compute(op::SHIFT_LEFT_LOGICAL, int, &[i, one]);
    let x_bits = m.compute(op::BITWISE_AND, int, &[shifted, two]);
    let y_bits = m.compute(op::BITWISE_AND, int, &[i, two]);
    let x = m.compute(op::CONVERT_S_TO_F, float, &[x_bits]);
    let y = m.compute(op::CONVERT_S_TO_F, float, &[y_bits]);
    let two_f = m.float_constant(2.0);
    let one_f = m.float_constant(1.0);
    let zero_f = m.float_constant(0.0);
    let x2 = m.compute(op::F_MUL, float, &[x, two_f]);
    let y2 = m.compute(op::F_MUL, float, &[y, two_f]);
    let minus_one = m.float_constant(-1.0);
    let x3 = m.compute(op::F_ADD, float, &[x2, minus_one]);
    let y3 = m.compute(op::F_ADD, float, &[y2, minus_one]);
    let vector = m.compute(op::COMPOSITE_CONSTRUCT, vec4, &[x3, y3, zero_f, one_f]);
    m.code(op::STORE, &[position, vector]);
    m.code(op::RETURN, &[]);
    m.code(op::FUNCTION_END, &[]);
    m.finish()
}

fn constant_fragment_shader(color: [f32; 4]) -> Vec<u32> {
    let mut m = Module::new();
    let void = m.void();
    let function_type = m.function_type(void);
    let float = m.float();
    let vec4 = m.vector(float, 4);
    let output_vec4 = m.pointer(value::STORAGE_OUTPUT, vec4);
    let target = m.global(output_vec4, value::STORAGE_OUTPUT);
    m.decorate(target, value::DECORATION_LOCATION, &[0]);
    let main = m.id();
    m.entry_point(value::EXECUTION_MODEL_FRAGMENT, main, "main", &[target]);
    m.execution_mode(main, value::EXECUTION_MODE_ORIGIN_UPPER_LEFT);
    m.code(
        op::FUNCTION,
        &[void, main, value::FUNCTION_CONTROL_NONE, function_type],
    );
    let label = m.id();
    m.code(op::LABEL, &[label]);
    let channels: Vec<u32> = color.iter().map(|&c| m.float_constant(c)).collect();
    let vector = m.compute(op::COMPOSITE_CONSTRUCT, vec4, &channels);
    m.code(op::STORE, &[target, vector]);
    m.code(op::RETURN, &[]);
    m.code(op::FUNCTION_END, &[]);
    m.finish()
}

#[test]
fn a_triangle_is_drawn_and_read_back() {
    let context = match Context::new() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("no vulkan here: {error:?}");
            return;
        }
    };
    eprintln!("vulkan device: {}", context.device.name);
    let device = context.vk();
    let format = vk::Format::R8G8B8A8_UNORM;
    let target = context
        .image(
            64,
            64,
            format,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            vk::ImageAspectFlags::COLOR,
        )
        .unwrap();
    // SAFETY: object creation with valid infos; everything is destroyed at the end
    unsafe {
        let modules: Vec<vk::ShaderModule> = [
            fullscreen_vertex_shader(),
            constant_fragment_shader([1.0, 0.5, 0.0, 1.0]),
        ]
        .iter()
        .map(|code| {
            device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)
                .unwrap()
        })
        .collect();
        let layout = device
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
            .unwrap();
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(modules[0])
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(modules[1])
                .name(c"main"),
        ];
        let formats = [format];
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let attachments = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .push_next(&mut rendering);
        let pipeline = device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
            .unwrap()[0];
        context
            .submit_and_wait(|device, command| {
                barrier(
                    device,
                    command,
                    &target,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                );
                let attachments = [vk::RenderingAttachmentInfo::default()
                    .image_view(target.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                let area = vk::Rect2D::default().extent(vk::Extent2D {
                    width: 64,
                    height: 64,
                });
                device.cmd_begin_rendering(
                    command,
                    &vk::RenderingInfo::default()
                        .render_area(area)
                        .layer_count(1)
                        .color_attachments(&attachments),
                );
                device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
                device.cmd_set_viewport(
                    command,
                    0,
                    &[vk::Viewport::default()
                        .width(64.0)
                        .height(64.0)
                        .max_depth(1.0)],
                );
                device.cmd_set_scissor(command, 0, &[area]);
                device.cmd_draw(command, 3, 1, 0, 0);
                device.cmd_end_rendering(command);
                barrier(
                    device,
                    command,
                    &target,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                );
            })
            .unwrap();
        let pixels = context
            .read_image(&target, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .unwrap();
        assert_eq!(&pixels[..4], &[255, 128, 0, 255], "pixel (0,0)");
        assert_eq!(
            &pixels[pixels.len() - 4..],
            &[255, 128, 0, 255],
            "last pixel"
        );
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        for module in modules {
            device.destroy_shader_module(module, None);
        }
    }
    context.destroy_image(&target);
}
