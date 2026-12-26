// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Guest RAM for the GPU on a host without a DMA heap: the memory the guest already has,
//! imported in place (VK_EXT_external_memory_host).

use std::ffi::{c_void, CStr};
use std::sync::Arc;

use ash::vk;
use frey_gpu::bus::GuestRam;

use crate::context::Context;
use crate::device::{has_extension, Device};
use crate::shared_memory::buffer_usage;

const EXTENSIONS: [&CStr; 1] = [ash::ext::external_memory_host::NAME];
const HANDLE: vk::ExternalMemoryHandleTypeFlags =
    vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;

pub fn requested() -> bool {
    std::env::var("FREY_SHARED_RAM").as_deref() == Ok("1")
}

pub(crate) fn extensions(
    _: &ash::Instance,
    _: vk::PhysicalDevice,
    available: &[vk::ExtensionProperties],
) -> &'static [&'static CStr] {
    if requested() && EXTENSIONS.iter().all(|name| has_extension(available, name)) {
        &EXTENSIONS
    } else {
        &[]
    }
}

pub(crate) struct ImportedRam {
    device: Arc<Device>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    _backing: frey_gpu::bus::HostBacking,
}

impl ImportedRam {
    pub(crate) fn buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// Ordinary guest RAM, seen by the GPU too
    pub(crate) fn attach<M: GuestRam>(
        ctx: &Context,
        _: frey_gpu::bus::RamId,
    ) -> Result<(Self, M), Box<dyn std::error::Error>> {
        let mut memory = M::default();
        let (place, backing) = memory
            .host_memory()
            .ok_or("guest RAM is not one host allocation")?;
        Ok((Self::import(ctx, place, M::BYTES, backing)?, memory))
    }

    fn import(
        ctx: &Context,
        place: *mut u8,
        bytes: u64,
        backing: frey_gpu::bus::HostBacking,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let device = &ctx.device;
        let host = ash::ext::external_memory_host::Device::new(&device.instance, &device.device);
        let mut limits = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut limits);
        // SAFETY: the physical device belongs to this instance
        unsafe {
            device
                .instance
                .get_physical_device_properties2(device.physical, &mut properties);
        }
        let alignment = limits.min_imported_host_pointer_alignment;
        if place as u64 % alignment != 0 || bytes % alignment != 0 {
            return Err(format!("guest RAM is not aligned to {alignment} bytes").into());
        }
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(HANDLE);
        let info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(buffer_usage())
            .push_next(&mut external);
        let mut ram = Self {
            _backing: backing,
            device: Arc::clone(device),
            // SAFETY: the import extension was enabled with this device
            buffer: unsafe { device.device.create_buffer(&info, None)? },
            memory: vk::DeviceMemory::null(),
        };
        let mut pointer = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: `place` starts `bytes` of live host memory
        let (requirements, asked) = unsafe {
            (
                device.device.get_buffer_memory_requirements(ram.buffer),
                (host.fp().get_memory_host_pointer_properties_ext)(
                    device.device.handle(),
                    HANDLE,
                    place as *const c_void,
                    &mut pointer,
                ),
            )
        };
        asked.result()?;
        let flags = vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
        let index = device
            .memory_type(
                requirements.memory_type_bits & pointer.memory_type_bits,
                flags,
            )
            .ok_or("no coherent memory type for guest RAM")?;
        let mut source = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(HANDLE)
            .host_pointer(place.cast());
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(bytes)
            .memory_type_index(index)
            .push_next(&mut source);
        // SAFETY: the imported range covers the whole buffer
        unsafe {
            ram.memory = device.device.allocate_memory(&info, None)?;
            device
                .device
                .bind_buffer_memory(ram.buffer, ram.memory, 0)?;
        }
        Ok(ram)
    }
}

impl Drop for ImportedRam {
    fn drop(&mut self) {
        // SAFETY: the owner retires all uses first; null handles are accepted
        unsafe {
            self.device.device.destroy_buffer(self.buffer, None);
            self.device.device.free_memory(self.memory, None);
        }
    }
}
