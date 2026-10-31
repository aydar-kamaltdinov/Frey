//! What every renderer part creates objects with: the device, a command pool, and helpers for
//! buffers, images and one-time command buffers.

use ash::vk;

use crate::device::{Device, DeviceError};

/// Faces of a cube image
pub const CUBE_FACES: u32 = 6;

pub struct Context {
    pub device: Device,
    pub pool: vk::CommandPool,
}

/// A buffer with its memory, host-visible (mapped) or device-local.
#[derive(Default)]
pub struct Buffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    /// Host address when mapped
    pub mapped: Option<*mut u8>,
}

// SAFETY: the mapping belongs to the buffer's memory, which moves with it; whoever owns the
// buffer is the only one writing through it
unsafe impl Send for Buffer {}

/// An image with its memory and a view of all of it.
pub struct Image {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub aspect: vk::ImageAspectFlags,
    /// Mip levels (1: the base level only)
    pub levels: u32,
}

impl Context {
    pub fn new() -> Result<Self, DeviceError> {
        let device = Device::new()?;
        // SAFETY: a pool for the device's queue family
        let pool = unsafe {
            device.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(device.queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };
        Ok(Self { device, pool })
    }

    pub fn vk(&self) -> &ash::Device {
        &self.device.device
    }

    fn allocate(
        &self,
        requirements: vk::MemoryRequirements,
        flags: vk::MemoryPropertyFlags,
    ) -> Result<vk::DeviceMemory, vk::Result> {
        let index = self
            .device
            .memory_type(requirements.memory_type_bits, flags)
            .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
        // SAFETY: a plain allocation of a valid type
        unsafe {
            self.vk().allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(index),
                None,
            )
        }
    }

    /// A host-visible, mapped buffer the CPU reads (GPU results): cached memory where the
    /// device has coherent cached memory (Adreno), else plain coherent memory. Uncached
    /// memory reads a word at a time from DRAM: copying a 1280x720 frame out of it took
    /// several percent of the GPU thread on the phone.
    pub fn readback_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Buffer, vk::Result> {
        let cached = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        // SAFETY: object creation with valid infos; the memory is bound once
        unsafe {
            let buffer = self.vk().create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(usage),
                None,
            )?;
            let requirements = self.vk().get_buffer_memory_requirements(buffer);
            let memory = match self.allocate(requirements, cached) {
                Ok(memory) => memory,
                Err(_) => self.allocate(
                    requirements,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )?,
            };
            self.vk().bind_buffer_memory(buffer, memory, 0)?;
            let mapped = self
                .vk()
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?
                .cast::<u8>();
            Ok(Buffer {
                buffer,
                memory,
                size,
                mapped: Some(mapped),
            })
        }
    }

    /// A buffer; host-visible and mapped when `host` (coherent memory).
    pub fn buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        host: bool,
    ) -> Result<Buffer, vk::Result> {
        let flags = if host {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        // SAFETY: object creation with valid infos; the memory is bound once
        unsafe {
            let buffer = self.vk().create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(usage),
                None,
            )?;
            let requirements = self.vk().get_buffer_memory_requirements(buffer);
            let memory = self.allocate(requirements, flags)?;
            self.vk().bind_buffer_memory(buffer, memory, 0)?;
            let mapped = if host {
                Some(
                    self.vk()
                        .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?
                        .cast::<u8>(),
                )
            } else {
                None
            };
            Ok(Buffer {
                buffer,
                memory,
                size,
                mapped,
            })
        }
    }

    pub fn image(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Image, vk::Result> {
        self.image_levels(width, height, format, usage, aspect, 1)
    }

    /// A 2D image with `levels` mip levels, its view covering them all.
    pub fn image_levels(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        levels: u32,
    ) -> Result<Image, vk::Result> {
        // SAFETY: object creation with valid infos; the memory is bound once
        unsafe {
            let image = self.vk().create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(levels)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?;
            let requirements = self.vk().get_image_memory_requirements(image);
            let memory = self.allocate(requirements, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            self.vk().bind_image_memory(image, memory, 0)?;
            let view = self.vk().create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(range(aspect)),
                None,
            )?;
            Ok(Image {
                image,
                memory,
                view,
                format,
                width,
                height,
                aspect,
                levels,
            })
        }
    }

    /// A 2D colour image whose view maps its components (`components`): one-channel
    /// textures read through the fetch swizzle without expanding texels.
    pub fn image_mapped(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        components: vk::ComponentMapping,
    ) -> Result<Image, vk::Result> {
        let plain = self.image(width, height, format, usage, vk::ImageAspectFlags::COLOR)?;
        // SAFETY: a second view of our image replaces the identity one
        unsafe {
            self.vk().destroy_image_view(plain.view, None);
            let view = self.vk().create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(plain.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .components(components)
                    .subresource_range(range(vk::ImageAspectFlags::COLOR)),
                None,
            )?;
            Ok(Image { view, ..plain })
        }
    }

    /// A sampled cube image (6 layers, +X -X +Y -Y +Z -Z) with a cube view.
    pub fn image_cube(
        &self,
        size: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<Image, vk::Result> {
        // SAFETY: object creation with valid infos; the memory is bound once
        unsafe {
            let image = self.vk().create_image(
                &vk::ImageCreateInfo::default()
                    .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE)
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: size,
                        height: size,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(CUBE_FACES)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?;
            let requirements = self.vk().get_image_memory_requirements(image);
            let memory = self.allocate(requirements, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            self.vk().bind_image_memory(image, memory, 0)?;
            let view = self.vk().create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::CUBE)
                    .format(format)
                    .subresource_range(range(vk::ImageAspectFlags::COLOR)),
                None,
            )?;
            Ok(Image {
                image,
                memory,
                view,
                format,
                width: size,
                height: size,
                aspect: vk::ImageAspectFlags::COLOR,
                levels: 1,
            })
        }
    }

    /// A sampled 3D image (`depth` slices) with a 3D view of all of it.
    pub fn image_3d(
        &self,
        width: u32,
        height: u32,
        depth: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<Image, vk::Result> {
        // SAFETY: object creation with valid infos; the memory is bound once
        unsafe {
            let image = self.vk().create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_3D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?;
            let requirements = self.vk().get_image_memory_requirements(image);
            let memory = self.allocate(requirements, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            self.vk().bind_image_memory(image, memory, 0)?;
            let view = self.vk().create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_3D)
                    .format(format)
                    .subresource_range(range(vk::ImageAspectFlags::COLOR)),
                None,
            )?;
            Ok(Image {
                image,
                memory,
                view,
                format,
                width,
                height,
                aspect: vk::ImageAspectFlags::COLOR,
                levels: 1,
            })
        }
    }

    /// Records `record` into a fresh command buffer, submits it and waits.
    pub fn submit_and_wait(
        &self,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<(), vk::Result> {
        // SAFETY: a command buffer from our pool, used once on our queue and freed after
        unsafe {
            let command = self.vk().allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            self.vk().begin_command_buffer(
                command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            record(self.vk(), command);
            self.vk().end_command_buffer(command)?;
            let commands = [command];
            self.vk().queue_submit(
                self.device.queue,
                &[vk::SubmitInfo::default().command_buffers(&commands)],
                vk::Fence::null(),
            )?;
            self.vk().queue_wait_idle(self.device.queue)?;
            self.vk().free_command_buffers(self.pool, &commands);
        }
        Ok(())
    }

    pub fn destroy_buffer(&self, buffer: &Buffer) {
        // SAFETY: the GPU is done with it (callers wait before)
        unsafe {
            self.vk().destroy_buffer(buffer.buffer, None);
            self.vk().free_memory(buffer.memory, None);
        }
    }

    pub fn destroy_image(&self, image: &Image) {
        // SAFETY: as in destroy_buffer
        unsafe {
            self.vk().destroy_image_view(image.view, None);
            self.vk().destroy_image(image.image, None);
            self.vk().free_memory(image.memory, None);
        }
    }

    /// Copies a whole color image to host memory (tests, captures; not the frame path).
    pub fn read_image(
        &self,
        image: &Image,
        layout: vk::ImageLayout,
    ) -> Result<Vec<u8>, vk::Result> {
        // Bytes a texel: reading every format as 4 left half of a 16:16:16:16 float image out
        // (Fable II's scene dumps read as black where the ground was)
        let texel = match image.format {
            vk::Format::R16G16B16A16_SFLOAT | vk::Format::R32G32_SFLOAT => 8,
            vk::Format::R32G32B32A32_SFLOAT => 16,
            vk::Format::R8_UNORM => 1,
            vk::Format::R16_SFLOAT | vk::Format::R16_UNORM | vk::Format::R8G8_UNORM => 2,
            _ => 4,
        };
        let size = image.width as u64 * image.height as u64 * texel;
        let staging = self.buffer(size, vk::BufferUsageFlags::TRANSFER_DST, true)?;
        self.submit_and_wait(|device, command| {
            barrier(
                device,
                command,
                image,
                layout,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
            // A depth/stencil image: its depth
            let aspect = if image.aspect.contains(vk::ImageAspectFlags::DEPTH) {
                vk::ImageAspectFlags::DEPTH
            } else {
                image.aspect
            };
            let region = vk::BufferImageCopy::default()
                .image_subresource(layers(aspect))
                .image_extent(vk::Extent3D {
                    width: image.width,
                    height: image.height,
                    depth: 1,
                });
            // SAFETY: the image is in TRANSFER_SRC layout, the buffer large enough
            unsafe {
                device.cmd_copy_image_to_buffer(
                    command,
                    image.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    &[region],
                )
            };
            barrier(
                device,
                command,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                layout,
            );
        })?;
        let mapped = staging.mapped.expect("host buffer");
        // SAFETY: the mapping holds `size` bytes the GPU finished writing
        let bytes = unsafe { std::slice::from_raw_parts(mapped, size as usize) }.to_vec();
        self.destroy_buffer(&staging);
        Ok(bytes)
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: the pool's buffers are all freed or finished
        unsafe {
            let _ = self.vk().device_wait_idle();
            self.vk().destroy_command_pool(self.pool, None);
        }
    }
}

/// The first mip level and every array layer (cube faces included).
pub fn range(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .level_count(vk::REMAINING_MIP_LEVELS)
        .layer_count(vk::REMAINING_ARRAY_LAYERS)
}

/// Fills levels 1.. of `image` (all in TRANSFER_DST, level 0 written) by halving blits of the
/// level above, then makes every level SHADER_READ_ONLY. Barriers are full, as `barrier`.
pub fn generate_mips(device: &ash::Device, command: vk::CommandBuffer, image: &Image) {
    let level_barrier = |base: u32, count: u32, from: vk::ImageLayout, to: vk::ImageLayout| {
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .old_layout(from)
            .new_layout(to)
            .image(image.image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(image.aspect)
                    .base_mip_level(base)
                    .level_count(count)
                    .layer_count(vk::REMAINING_ARRAY_LAYERS),
            )
    };
    let size = |level: u32| {
        (
            (image.width >> level).max(1) as i32,
            (image.height >> level).max(1) as i32,
        )
    };
    // SAFETY: recording into a command buffer being recorded; the levels are in the layouts
    // the barriers name
    unsafe {
        for level in 1..image.levels {
            let barriers = [level_barrier(
                level - 1,
                1,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )];
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers),
            );
            let ((sw, sh), (dw, dh)) = (size(level - 1), size(level));
            let blit = vk::ImageBlit::default()
                .src_subresource(layers(image.aspect).mip_level(level - 1))
                .src_offsets([vk::Offset3D::default(), vk::Offset3D { x: sw, y: sh, z: 1 }])
                .dst_subresource(layers(image.aspect).mip_level(level))
                .dst_offsets([vk::Offset3D::default(), vk::Offset3D { x: dw, y: dh, z: 1 }]);
            device.cmd_blit_image(
                command,
                image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[blit],
                vk::Filter::LINEAR,
            );
        }
        let barriers = [
            level_barrier(
                0,
                image.levels - 1,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            ),
            level_barrier(
                image.levels - 1,
                1,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            ),
        ];
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().image_memory_barriers(&barriers),
        );
    }
}

pub fn layers(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(aspect)
        .layer_count(1)
}

/// A full barrier moving `image` between layouts (correct, not minimal: the first renderer
/// orders everything; finer stages come with profiling).
pub fn barrier(
    device: &ash::Device,
    command: vk::CommandBuffer,
    image: &Image,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) {
    image_barrier(device, command, image.image, image.aspect, from, to);
}

/// `barrier` by handle.
pub fn image_barrier(
    device: &ash::Device,
    command: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) {
    let barrier = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(from)
        .new_layout(to)
        .image(image)
        .subresource_range(range(aspect));
    let barriers = [barrier];
    // SAFETY: recording into a command buffer being recorded
    unsafe {
        device.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().image_memory_barriers(&barriers),
        )
    };
}
