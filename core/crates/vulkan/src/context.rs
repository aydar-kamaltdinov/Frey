// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! What every renderer part creates objects with: the device, a command pool, and helpers for
//! buffers, images and one-time command buffers.

use ash::vk;

use crate::device::{Device, DeviceError};

/// Faces of a cube image
pub const CUBE_FACES: u32 = 6;
/// Base mip level only (no mip chain)
const SINGLE_MIP_LEVEL: u32 = 1;

pub struct Context {
    /// Shared with the recording thread (`recorder`), which presents with it
    pub device: std::sync::Arc<Device>,
    pub pool: vk::CommandPool,
    /// Device memory for images, handed out in places of large blocks (`ImageMemory`)
    image_memory: std::sync::Mutex<ImageMemory>,
    /// Blocks allocated ahead on a thread of their own (`spare_blocks`)
    spare: std::sync::Arc<SpareBlocks>,
    spare_worker: Option<std::thread::JoinHandle<()>>,
}

/// Image memory blocks allocated ahead: allocating device memory costs time in proportion
/// to its size on Adreno (the kernel hands out and clears pages), so blocks come from a
/// thread (`frey-image-memory`) that keeps `SPARE_BLOCKS` ready, not from the GPU thread
#[derive(Default)]
struct SpareBlocks {
    /// (memory type index, memory) ready; `stop` ends the thread
    ready: std::sync::Mutex<(Vec<(u32, vk::DeviceMemory)>, Option<u32>, bool)>,
    changed: std::sync::Condvar,
}

/// Blocks kept ready per memory type: a scene's first textures take several blocks at once
/// (GoW start.rec: 7); with 1 ready, 2 were allocated on the GPU thread (27 ms on Adreno 830)
const SPARE_BLOCKS: usize = 3;

/// Bytes of one block of image memory
const IMAGE_BLOCK_BYTES: u64 = 64 << 20;
/// Images larger than this get memory of their own (allocated on the calling thread: 3 such
/// images cost 13 ms on Adreno 830 with a quarter-block limit)
const IMAGE_PLACE_LIMIT: u64 = IMAGE_BLOCK_BYTES / 2;

/// Images' device memory as places in blocks: a vkAllocateMemory per image cost ~1 ms on
/// Adreno 830 (kgsl_sharedmem_alloc), most of a texture upload's time at a scene's start.
/// Invariant: the free places of a block, by offset, never overlap or touch (merged).
#[derive(Default)]
struct ImageMemory {
    /// Per memory type index, its blocks
    blocks: frey_gpu::fast_hash::FastMap<u32, Vec<ImageBlock>>,
}

struct ImageBlock {
    memory: vk::DeviceMemory,
    /// Free places: offset → bytes
    free: std::collections::BTreeMap<u64, u64>,
}

/// Where an image's memory is: a place in a block (memory type, block), or its own
pub type ImagePlace = Option<(u32, usize)>;

impl ImageBlock {
    /// A place of `size` bytes aligned to `alignment`, first fit
    fn take(&mut self, size: u64, alignment: u64) -> Option<u64> {
        let (&start, &length) = self.free.iter().find(|(&start, &length)| {
            let aligned = start.next_multiple_of(alignment);
            aligned + size <= start + length
        })?;
        let aligned = start.next_multiple_of(alignment);
        self.free.remove(&start);
        if aligned > start {
            self.free.insert(start, aligned - start);
        }
        let end = aligned + size;
        if end < start + length {
            self.free.insert(end, start + length - end);
        }
        Some(aligned)
    }

    /// Returns a place, merged with its free neighbours
    fn give_back(&mut self, mut offset: u64, mut size: u64) {
        // A place already free: given back twice, so two images would share its memory
        let overlaps = self
            .free
            .range(..offset + size)
            .next_back()
            .is_some_and(|(&start, &length)| start + length > offset);
        if overlaps {
            eprintln!("image memory {offset:#x}+{size:#x} given back while (part of it) free");
        }
        if let Some((&before, &length)) = self.free.range(..offset).next_back() {
            if before + length == offset {
                self.free.remove(&before);
                offset = before;
                size += length;
            }
        }
        if let Some(&length) = self.free.get(&(offset + size)) {
            self.free.remove(&(offset + size));
            size += length;
        }
        self.free.insert(offset, size);
    }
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
    /// Its place in image memory (`Context::bind_image`): offset, bytes, block
    pub memory_offset: u64,
    pub memory_size: u64,
    pub place: ImagePlace,
    pub view: vk::ImageView,
    /// An `R8G8B8A8_SRGB` view of an `R8G8B8A8_UNORM` resolve output (`output_image`): a
    /// texture reading the output with gamma channels decodes them to linear. Of an
    /// `R8G8B8A8_UNORM` colour target (`image_msaa`): draws in the gamma format encode through it
    pub srgb_view: Option<vk::ImageView>,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub aspect: vk::ImageAspectFlags,
    /// Mip levels (1: the base level only)
    pub levels: u32,
}

/// Bytes per texel in a staging buffer, before packing into a guest format.
pub(crate) fn texel_bytes(format: vk::Format) -> u32 {
    match format {
        vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R32G32_SFLOAT => 8,
        vk::Format::R32G32B32A32_SFLOAT => 16,
        vk::Format::R8_UNORM => 1,
        vk::Format::R16_SFLOAT | vk::Format::R16_UNORM | vk::Format::R8G8_UNORM => 2,
        _ => 4,
    }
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
        let device = std::sync::Arc::new(device);
        let spare = std::sync::Arc::new(SpareBlocks::default());
        // The memory type of a sampled colour image, from a probe image: the spare blocks are
        // allocated from the start instead of after the first texture asked (that first block
        // was allocated on the GPU thread)
        // SAFETY: a probe image created and destroyed here
        unsafe {
            let probe = device.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(vk::Extent3D {
                        width: 64,
                        height: 64,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::SAMPLED
                            | vk::ImageUsageFlags::TRANSFER_DST
                            | vk::ImageUsageFlags::TRANSFER_SRC,
                    )
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            );
            if let Ok(probe) = probe {
                let bits = device
                    .device
                    .get_image_memory_requirements(probe)
                    .memory_type_bits;
                device.device.destroy_image(probe, None);
                if let Some(index) = device.memory_type(bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                {
                    spare.ready.lock().unwrap_or_else(|p| p.into_inner()).1 = Some(index);
                }
            }
        }
        let spare_worker = {
            let (device, spare) = (device.clone(), spare.clone());
            std::thread::Builder::new()
                .name("frey-image-memory".into())
                .spawn(move || spare_blocks(&device, &spare))
                .ok()
        };
        Ok(Self {
            device,
            pool,
            image_memory: Default::default(),
            spare,
            spare_worker,
        })
    }

    pub fn vk(&self) -> &ash::Device {
        &self.device.device
    }

    /// Device-local memory for `image`, bound: a place in a block, or memory of its own when
    /// large; (memory, offset, bytes, place)
    fn bind_image(
        &self,
        image: vk::Image,
    ) -> Result<(vk::DeviceMemory, u64, u64, ImagePlace), vk::Result> {
        // SAFETY: requirements of our image
        let requirements = unsafe { self.vk().get_image_memory_requirements(image) };
        if requirements.size > IMAGE_PLACE_LIMIT {
            let began = now();
            let memory = self.allocate(requirements, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            // count in the high half, microseconds in the low one
            cost(7, (1 << 32) + began.elapsed().as_micros() as u64);
            // SAFETY: fresh memory of the image's requirements
            unsafe { self.vk().bind_image_memory(image, memory, 0)? };
            return Ok((memory, 0, requirements.size, None));
        }
        let index = self
            .device
            .memory_type(
                requirements.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
        let mut images = self.image_memory.lock().unwrap_or_else(|p| p.into_inner());
        let blocks = images.blocks.entry(index).or_default();
        let found = blocks.iter_mut().enumerate().find_map(|(n, block)| {
            block
                .take(requirements.size, requirements.alignment)
                .map(|offset| (n, offset))
        });
        let (n, offset) = match found {
            Some(found) => found,
            None => {
                let memory = match self.take_spare(index) {
                    Some(memory) => {
                        cost(6, 1);
                        memory
                    }
                    None => {
                        let began = now();
                        let block_requirements = vk::MemoryRequirements {
                            size: IMAGE_BLOCK_BYTES,
                            ..requirements
                        };
                        let memory = self
                            .allocate(block_requirements, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
                        cost(2, 1);
                        cost(3, began.elapsed().as_nanos() as u64);
                        memory
                    }
                };
                let mut block = ImageBlock {
                    memory,
                    free: std::collections::BTreeMap::from([(0, IMAGE_BLOCK_BYTES)]),
                };
                let offset = block
                    .take(requirements.size, requirements.alignment)
                    .expect("a new block holds it");
                blocks.push(block);
                (blocks.len() - 1, offset)
            }
        };
        let memory = blocks[n].memory;
        // SAFETY: a free place of a block of the right type, aligned as required
        unsafe { self.vk().bind_image_memory(image, memory, offset)? };
        Ok((memory, offset, requirements.size, Some((index, n))))
    }

    /// A block of memory type `index` allocated ahead, if one is ready; asks for the next
    fn take_spare(&self, index: u32) -> Option<vk::DeviceMemory> {
        let mut ready = self.spare.ready.lock().unwrap_or_else(|p| p.into_inner());
        ready.1 = Some(index);
        let taken = ready
            .0
            .iter()
            .position(|&(i, _)| i == index)
            .map(|at| ready.0.swap_remove(at).1);
        drop(ready);
        self.spare.changed.notify_all();
        taken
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

    /// A buffer; host-visible and mapped when `host`. Host memory is coherent and, where the
    /// device has a coherent cached type (Adreno with I/O coherency, Apple), also cached:
    /// uncached memory reads a word at a time from DRAM (copying a 1280x720 frame out of it
    /// took several percent of the GPU thread on the phone), and the GPU reads uploads in
    /// cached memory through the same coherent path.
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
        self.create_buffer(size, usage, flags, host)
    }

    /// Creates, allocates, binds and optionally maps one buffer. A failed step releases
    /// everything acquired by the preceding steps before returning the error.
    fn create_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        flags: vk::MemoryPropertyFlags,
        prefer_cached: bool,
    ) -> Result<Buffer, vk::Result> {
        let device = self.vk();
        // SAFETY: the create info describes this buffer's byte count and usage.
        let buffer = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(usage),
                None,
            )
        }?;
        // SAFETY: buffer has just been created on this device.
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let memory = if prefer_cached {
            self.allocate(requirements, flags | vk::MemoryPropertyFlags::HOST_CACHED)
                .or_else(|_| self.allocate(requirements, flags))
        } else {
            self.allocate(requirements, flags)
        };
        let memory = match memory {
            Ok(memory) => memory,
            Err(error) => {
                // SAFETY: the buffer was never submitted and has no bound memory.
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(error);
            }
        };
        let mut owned = Buffer {
            buffer,
            memory,
            size,
            mapped: None,
        };
        let bind = || {
            // SAFETY: the memory satisfies this buffer's requirements and is bound only once.
            unsafe {
                device.bind_buffer_memory(buffer, memory, 0)?;
                if flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
                    device
                        .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                        .map(|mapped| Some(mapped.cast()))
                } else {
                    Ok(None)
                }
            }
        };
        match bind() {
            Ok(mapped) => {
                owned.mapped = mapped;
                Ok(owned)
            }
            Err(error) => {
                self.destroy_buffer(&owned);
                Err(error)
            }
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
        self.image_levels(width, height, format, usage, aspect, SINGLE_MIP_LEVEL)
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
        self.image_levels_mapped(
            width,
            height,
            format,
            usage,
            aspect,
            levels,
            vk::ComponentMapping::default(),
        )
    }

    /// A 2D multisampled image (1 mip level), for hardware MSAA color and depth targets;
    /// an `R8G8B8A8_UNORM` one also gets an `R8G8B8A8_SRGB` view (`Image::srgb_view`).
    pub fn image_msaa(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        samples: vk::SampleCountFlags,
    ) -> Result<Image, vk::Result> {
        self.image_2d(
            width,
            height,
            format,
            usage,
            aspect,
            SINGLE_MIP_LEVEL,
            samples,
            vk::ComponentMapping::default(),
            true,
        )
    }

    /// `image_levels` whose view maps its components (`components`: the fetch swizzle of a
    /// native compressed texture)
    #[allow(clippy::too_many_arguments)]
    pub fn image_levels_mapped(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        levels: u32,
        components: vk::ComponentMapping,
    ) -> Result<Image, vk::Result> {
        self.image_2d(
            width,
            height,
            format,
            usage,
            aspect,
            levels,
            vk::SampleCountFlags::TYPE_1,
            components,
            false,
        )
    }

    /// A resolve output (or a texture copied from outputs): `image` that also gets an
    /// `R8G8B8A8_SRGB` view (`Image::srgb_view`) when it is `R8G8B8A8_UNORM`, for textures
    /// reading it with gamma channels. Such images are made mutable in format
    pub fn output_image(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<Image, vk::Result> {
        self.image_2d(
            width,
            height,
            format,
            usage,
            vk::ImageAspectFlags::COLOR,
            SINGLE_MIP_LEVEL,
            vk::SampleCountFlags::TYPE_1,
            vk::ComponentMapping::default(),
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn image_2d(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        levels: u32,
        samples: vk::SampleCountFlags,
        components: vk::ComponentMapping,
        with_srgb_view: bool,
    ) -> Result<Image, vk::Result> {
        // An sRGB view needs the image mutable in format, limited to the two formats viewed
        let srgb_mutable = with_srgb_view && format == vk::Format::R8G8B8A8_UNORM;
        let view_formats = [vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB];
        let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
        // SAFETY: object creation with valid infos; the memory is bound once
        unsafe {
            let began = now();
            let mut info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
                .mip_levels(levels)
                .array_layers(1)
                .samples(samples)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            if srgb_mutable {
                info = info
                    .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
                    .push_next(&mut format_list);
            }
            let image = self.vk().create_image(&info, None)?;
            let created = now();
            cost(0, (created - began).as_nanos() as u64);
            let (memory, memory_offset, memory_size, place) = self.bind_image(image)?;
            let bound = now();
            cost(1, (bound - created).as_nanos() as u64);
            let view = self.vk().create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .components(components)
                    .subresource_range(range(aspect)),
                None,
            )?;
            let srgb_view = if srgb_mutable {
                Some(
                    self.vk().create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(vk::Format::R8G8B8A8_SRGB)
                            .components(components)
                            .subresource_range(range(aspect)),
                        None,
                    )?,
                )
            } else {
                None
            };
            cost(5, bound.elapsed().as_nanos() as u64);
            cost(4, 1);
            Ok(Image {
                image,
                memory,
                memory_offset,
                memory_size,
                place,
                view,
                srgb_view,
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
        self.image_levels_mapped(
            width,
            height,
            format,
            usage,
            vk::ImageAspectFlags::COLOR,
            SINGLE_MIP_LEVEL,
            components,
        )
    }

    /// A sampled cube image (6 layers, +X -X +Y -Y +Z -Z) with a cube view.
    pub fn image_cube(
        &self,
        size: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<Image, vk::Result> {
        self.image_cube_mapped(size, format, usage, vk::ComponentMapping::default())
    }

    pub(crate) fn image_cube_mapped(
        &self,
        size: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        components: vk::ComponentMapping,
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
                    .mip_levels(SINGLE_MIP_LEVEL)
                    .array_layers(CUBE_FACES)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?;
            let (memory, memory_offset, memory_size, place) = self.bind_image(image)?;
            let view = self.vk().create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::CUBE)
                    .components(components)
                    .format(format)
                    .subresource_range(range(vk::ImageAspectFlags::COLOR)),
                None,
            )?;
            Ok(Image {
                image,
                memory,
                memory_offset,
                memory_size,
                place,
                view,
                srgb_view: None,
                format,
                width: size,
                height: size,
                aspect: vk::ImageAspectFlags::COLOR,
                levels: SINGLE_MIP_LEVEL,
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
        components: vk::ComponentMapping,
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
                    .mip_levels(SINGLE_MIP_LEVEL)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?;
            let (memory, memory_offset, memory_size, place) = self.bind_image(image)?;
            let view = self.vk().create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_3D)
                    .format(format)
                    .components(components)
                    .subresource_range(range(vk::ImageAspectFlags::COLOR)),
                None,
            )?;
            Ok(Image {
                image,
                memory,
                memory_offset,
                memory_size,
                place,
                view,
                srgb_view: None,
                format,
                width,
                height,
                aspect: vk::ImageAspectFlags::COLOR,
                levels: SINGLE_MIP_LEVEL,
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
            {
                let queue = self.device.queue.lock();
                self.vk().queue_submit(
                    queue.handle,
                    &[vk::SubmitInfo::default().command_buffers(&commands)],
                    vk::Fence::null(),
                )?;
                self.vk().queue_wait_idle(queue.handle)?;
            }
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
            if let Some(srgb_view) = image.srgb_view {
                self.vk().destroy_image_view(srgb_view, None);
            }
            self.vk().destroy_image_view(image.view, None);
            self.vk().destroy_image(image.image, None);
        }
        match image.place {
            Some((index, n)) => {
                let mut images = self.image_memory.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(block) = images
                    .blocks
                    .get_mut(&index)
                    .and_then(|blocks| blocks.get_mut(n))
                {
                    block.give_back(image.memory_offset, image.memory_size);
                }
            }
            // SAFETY: memory of its own, no longer bound to a live image
            None => unsafe { self.vk().free_memory(image.memory, None) },
        }
    }

    /// Copies a whole color image to host memory (tests, captures; not the frame path).
    pub fn read_image(
        &self,
        image: &Image,
        layout: vk::ImageLayout,
    ) -> Result<Vec<u8>, vk::Result> {
        self.read_image_level(image, layout, 0)
    }

    pub(crate) fn read_image_level(
        &self,
        image: &Image,
        layout: vk::ImageLayout,
        level: u32,
    ) -> Result<Vec<u8>, vk::Result> {
        assert!(level < image.levels);
        let width = (image.width >> level).max(1);
        let height = (image.height >> level).max(1);
        // Vulkan copies compressed blocks, including the last partial block.
        let blocks = u64::from(width.div_ceil(4)) * u64::from(height.div_ceil(4));
        let size = match image.format {
            vk::Format::BC1_RGBA_UNORM_BLOCK
            | vk::Format::BC1_RGBA_SRGB_BLOCK
            | vk::Format::BC4_UNORM_BLOCK
            | vk::Format::BC4_SNORM_BLOCK => blocks * 8,
            vk::Format::BC2_UNORM_BLOCK
            | vk::Format::BC2_SRGB_BLOCK
            | vk::Format::BC3_UNORM_BLOCK
            | vk::Format::BC3_SRGB_BLOCK
            | vk::Format::BC5_UNORM_BLOCK
            | vk::Format::BC5_SNORM_BLOCK => blocks * 16,
            _ => u64::from(width) * u64::from(height) * u64::from(texel_bytes(image.format)),
        };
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
                .image_subresource(layers(aspect).mip_level(level))
                .image_extent(vk::Extent3D {
                    width,
                    height,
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
        {
            let mut ready = self.spare.ready.lock().unwrap_or_else(|p| p.into_inner());
            ready.2 = true;
        }
        self.spare.changed.notify_all();
        if let Some(worker) = self.spare_worker.take() {
            // The worker also owns the device. Join it before Vulkan objects are destroyed or
            // a caller returns from dropping its last context.
            let _ = worker.join();
        }
        // SAFETY: the pool's buffers are all freed or finished
        unsafe {
            let _ = {
                let _held = self.device.queue.lock();
                self.vk().device_wait_idle()
            };
            self.vk().destroy_command_pool(self.pool, None);
            let images = self.image_memory.lock().unwrap_or_else(|p| p.into_inner());
            for block in images.blocks.values().flatten() {
                self.vk().free_memory(block.memory, None);
            }
            let mut ready = self.spare.ready.lock().unwrap_or_else(|p| p.into_inner());
            for (_, memory) in ready.0.drain(..) {
                self.vk().free_memory(memory, None);
            }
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
    generate_mips_of(device, command, MipChain::of(image));
}

/// What `generate_mips` needs of an image (handles and sizes: copied into recorded commands)
#[derive(Clone, Copy)]
pub struct MipChain {
    pub image: vk::Image,
    pub aspect: vk::ImageAspectFlags,
    pub width: u32,
    pub height: u32,
    pub levels: u32,
}

impl MipChain {
    pub fn of(image: &Image) -> Self {
        Self {
            image: image.image,
            aspect: image.aspect,
            width: image.width,
            height: image.height,
            levels: image.levels,
        }
    }
}

/// `generate_mips` by handle and sizes
pub fn generate_mips_of(device: &ash::Device, command: vk::CommandBuffer, image: MipChain) {
    let shaders = vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS
        | vk::PipelineStageFlags2::FRAGMENT_SHADER
        | vk::PipelineStageFlags2::COMPUTE_SHADER;
    let level_barrier = |base: u32,
                         count: u32,
                         from: vk::ImageLayout,
                         to: vk::ImageLayout,
                         src_stage: vk::PipelineStageFlags2,
                         src_access: vk::AccessFlags2,
                         dst_stage: vk::PipelineStageFlags2,
                         dst_access: vk::AccessFlags2| {
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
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
                vk::PipelineStageFlags2::ALL_TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::ALL_TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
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
                vk::PipelineStageFlags2::ALL_TRANSFER,
                vk::AccessFlags2::NONE,
                shaders,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            ),
            level_barrier(
                image.levels - 1,
                1,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::ALL_TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                shaders,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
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
/// The stages using an image in `layout`, what they read and what they write; None for
/// layouts whose users are not known here (GENERAL, PRESENT_SRC, ...)
pub(crate) fn layout_scope(
    layout: vk::ImageLayout,
) -> Option<(vk::PipelineStageFlags2, vk::AccessFlags2, vk::AccessFlags2)> {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    // Every stage that samples images (pre-rasterization covers the tessellation stages
    // without naming them: they are valid only with the tessellation feature)
    let shaders = S::PRE_RASTERIZATION_SHADERS | S::FRAGMENT_SHADER | S::COMPUTE_SHADER;
    Some(match layout {
        // Nothing to wait for: its contents are discarded
        L::UNDEFINED => (S::NONE, A::NONE, A::NONE),
        L::COLOR_ATTACHMENT_OPTIMAL => (
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_READ,
            A::COLOR_ATTACHMENT_WRITE,
        ),
        L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            A::DEPTH_STENCIL_ATTACHMENT_READ,
            A::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        L::DEPTH_STENCIL_READ_ONLY_OPTIMAL => (
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS | shaders,
            A::DEPTH_STENCIL_ATTACHMENT_READ | A::SHADER_SAMPLED_READ,
            A::NONE,
        ),
        L::SHADER_READ_ONLY_OPTIMAL => (shaders, A::SHADER_SAMPLED_READ, A::NONE),
        L::TRANSFER_SRC_OPTIMAL => (S::ALL_TRANSFER, A::TRANSFER_READ, A::NONE),
        L::TRANSFER_DST_OPTIMAL => (S::ALL_TRANSFER, A::NONE, A::TRANSFER_WRITE),
        // Presentation synchronizes through the submit signal semaphore, so no downstream stage
        // wait is needed when transitioning into PRESENT_SRC_KHR.
        L::PRESENT_SRC_KHR => (S::NONE, A::NONE, A::NONE),
        _ => return None,
    })
}

pub fn image_barrier(
    device: &ash::Device,
    command: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) {
    // Scoped by what each layout is used for (Vulkan synchronization: a layout's users are
    // the stages that wait and are waited for); unknown layouts keep the full barrier. Full
    // barriers at every transition drained the GPU's pipeline at each of Fable II's 28
    // resolves a frame (1.6 ms of 15.9 between its passes)
    let (src_stage, src_access) = match layout_scope(from) {
        Some((stages, _, writes)) => (stages, writes),
        None => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE,
        ),
    };
    let (dst_stage, dst_access) = match layout_scope(to) {
        Some((stages, reads, writes)) => (stages, reads | writes),
        None => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
    };
    let barrier = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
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

/// What making images cost on the calling thread (ns, counts), for the report: creating the
/// image, binding memory (of it: blocks allocated there because no spare was ready, and their
/// time), creating the view, images made, spare blocks taken
pub static IMAGE_COSTS: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];

fn cost(index: usize, nanos: u64) {
    IMAGE_COSTS[index].fetch_add(nanos, std::sync::atomic::Ordering::Relaxed);
}

fn now() -> std::time::Instant {
    std::time::Instant::now()
}

/// The image costs as a report line
pub fn image_costs_report() -> String {
    let v: Vec<u64> = IMAGE_COSTS
        .iter()
        .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
        .collect();
    format!(
        "\n  images made: {} (create {:.1} ms, bind memory {:.1} ms of which {} blocks allocated in place {:.1} ms, views {:.1} ms; {} spare blocks taken; large images with memory of their own {} in {:.1} ms)",
        v[4], v[0] as f64 / 1e6, v[1] as f64 / 1e6, v[2], v[3] as f64 / 1e6, v[5] as f64 / 1e6, v[6], v[7] >> 32, (v[7] & 0xFFFF_FFFF) as f64 / 1e3
    )
}

/// The spare block thread: keeps `SPARE_BLOCKS` image memory blocks ready for the memory type
/// last asked for (the first ask names it; until then it sleeps)
fn spare_blocks(device: &Device, spare: &SpareBlocks) {
    loop {
        let index = {
            let mut ready = spare.ready.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if ready.2 {
                    return;
                }
                if let Some(index) = ready.1 {
                    if ready.0.iter().filter(|&&(i, _)| i == index).count() < SPARE_BLOCKS {
                        break index;
                    }
                }
                ready = spare.changed.wait(ready).unwrap_or_else(|p| p.into_inner());
            }
        };
        // SAFETY: a plain allocation of a valid type
        let memory = unsafe {
            device.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(IMAGE_BLOCK_BYTES)
                    .memory_type_index(index),
                None,
            )
        };
        let Ok(memory) = memory else { return };
        let mut ready = spare.ready.lock().unwrap_or_else(|p| p.into_inner());
        if ready.2 {
            // SAFETY: never used
            unsafe { device.device.free_memory(memory, None) };
            return;
        }
        ready.0.push((index, memory));
    }
}

#[cfg(test)]
mod spare_worker_tests {
    use super::*;

    #[test]
    #[ignore = "needs a Vulkan device"]
    fn dropping_a_context_releases_the_spare_allocator_device_reference() {
        let context = Context::new().expect("Vulkan device");
        assert!(context.spare_worker.is_some());
        let device = std::sync::Arc::downgrade(&context.device);
        drop(context);
        assert!(device.upgrade().is_none());
    }
}
