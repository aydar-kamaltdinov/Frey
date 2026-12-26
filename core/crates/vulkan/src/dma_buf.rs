// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Android DMA-BUF import for guest RAM. The system heap supplies the original
//! descriptor for Fastmem aliases. Vulkan takes ownership of a duplicate only
//! on successful import (VK_KHR_external_memory_fd, VK_EXT_external_memory_dma_buf).

use std::ffi::CStr;
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
use std::sync::Arc;

use ash::vk;

use crate::context::Context;
use crate::device::{has_extension, Device};
use crate::shared_memory::buffer_usage;

const EXTENSIONS: [&CStr; 2] = [
    ash::khr::external_memory_fd::NAME,
    ash::ext::external_memory_dma_buf::NAME,
];
const HANDLE: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;

pub fn requested() -> bool {
    std::env::var_os("FREY_SHARED_RAM")
        .map_or(option_env!("FREY_TEST_SHARED_RAM") == Some("true"), |v| {
            v == "1"
        })
        && std::env::var("FREY_FASTMEM").as_deref() != Ok("0")
}

pub(crate) fn extensions(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    available: &[vk::ExtensionProperties],
) -> &'static [&'static CStr] {
    if !requested() || !EXTENSIONS.iter().all(|name| has_extension(available, name)) {
        return &[];
    }
    let info = vk::PhysicalDeviceExternalBufferInfo::default()
        .handle_type(HANDLE)
        .usage(buffer_usage());
    let mut props = vk::ExternalBufferProperties::default();
    // SAFETY: the selected physical device belongs to this instance.
    unsafe { instance.get_physical_device_external_buffer_properties(physical, &info, &mut props) };
    if props
        .external_memory_properties
        .external_memory_features
        .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
    {
        &EXTENSIONS
    } else {
        &[]
    }
}

// Linux UAPI linux/dma-heap.h, struct dma_heap_allocation_data.
#[repr(C)]
struct Allocation {
    len: u64,
    fd: u32,
    fd_flags: u32,
    heap_flags: u64,
}

fn allocate(bytes: u64) -> std::io::Result<OwnedFd> {
    const ALLOC: libc::c_int = libc::_IOWR::<Allocation>(b'H' as u32, 0);
    let heap = std::fs::File::open("/dev/dma_heap/system")?;
    let mut data = Allocation {
        len: bytes,
        fd: 0,
        fd_flags: (libc::O_RDWR | libc::O_CLOEXEC) as u32,
        heap_flags: 0,
    };
    // SAFETY: ALLOC writes the newly owned descriptor into the UAPI structure.
    if unsafe { libc::ioctl(heap.as_raw_fd(), ALLOC, &mut data) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: the successful ioctl gave us sole ownership.
    Ok(unsafe { OwnedFd::from_raw_fd(data.fd as i32) })
}

pub(crate) struct ImportedRam {
    device: Arc<Device>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

const PROBE_PAGE: usize = 4096;

impl ImportedRam {
    pub(crate) fn buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// Guest RAM made from the imported allocation
    pub(crate) fn attach<M: frey_gpu::bus::GuestRam>(
        ctx: &Context,
        id: frey_gpu::bus::RamId,
    ) -> Result<(Self, M), Box<dyn std::error::Error>> {
        let (ram, fd) = Self::new(ctx, M::BYTES)?;
        // SAFETY: the fresh allocation passed the coherency probe. The buffer
        // and its identity stay together for the lifetime of the renderer.
        let memory =
            unsafe { M::from_dma_buf(fd, id) }.ok_or("Fastmem cannot map the shared allocation")?;
        Ok((ram, memory))
    }

    /// An unsupported device does not open the heap. Allocation or binding failure
    /// leaves the caller free to use ordinary guest RAM.
    fn new(ctx: &Context, bytes: u64) -> Result<(Self, std::fs::File), Box<dyn std::error::Error>> {
        let device = &ctx.device;
        if bytes < (2 * PROBE_PAGE) as u64 {
            return Err("insufficient guest RAM for the coherence check".into());
        }
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(HANDLE);
        let info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(buffer_usage())
            .push_next(&mut external);
        // SAFETY: both import extensions and this usage were checked before device creation.
        let buffer = unsafe { device.device.create_buffer(&info, None)? };
        let mut ram = Self {
            device: Arc::clone(device),
            buffer,
            memory: vk::DeviceMemory::null(),
        };
        let fd = ram.bind()?;
        ram.verify(ctx, &fd)?;
        Ok((ram, fd.into()))
    }

    fn bind(&mut self) -> Result<OwnedFd, Box<dyn std::error::Error>> {
        let device = &self.device;
        let vk = &device.device;
        // SAFETY: the buffer was created on this device.
        let req = unsafe { vk.get_buffer_memory_requirements(self.buffer) };
        let fd = allocate(req.size)?;
        let import = ash::khr::external_memory_fd::Device::new(&device.instance, vk);
        let mut properties = vk::MemoryFdPropertiesKHR::default();
        // SAFETY: the fd remains owned here throughout the query.
        unsafe { import.get_memory_fd_properties(HANDLE, fd.as_raw_fd(), &mut properties)? };
        let flags = vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let index = device
            .memory_type(req.memory_type_bits & properties.memory_type_bits, flags)
            .ok_or("no cached coherent DMA-BUF memory type")?;
        let copy = fd.try_clone()?;
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(self.buffer);
        let mut source = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(HANDLE)
            .fd(copy.as_raw_fd());
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(index)
            .push_next(&mut dedicated)
            .push_next(&mut source);
        // SAFETY: allocation matches the dedicated buffer and the heap allocation.
        self.memory = unsafe { vk.allocate_memory(&info, None)? };
        let _ = copy.into_raw_fd();
        // SAFETY: the imported memory covers the buffer starting at offset zero.
        unsafe { vk.bind_buffer_memory(self.buffer, self.memory, 0)? };
        Ok(fd)
    }

    /// Verify the actual imported allocation before handing its descriptor to
    /// Fastmem. The second page models an independent guest address.
    fn verify(&self, ctx: &Context, fd: &OwnedFd) -> Result<(), Box<dyn std::error::Error>> {
        const MARKER: u32 = 0xb714_fade;
        // SAFETY: the caller checked the allocation size. Both words are aligned
        // and untouched by anyone else until the guest loader takes over.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                PROBE_PAGE * 2,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error().into());
        }
        let src = ptr.cast::<u32>();
        let dst = src.wrapping_add(PROBE_PAGE / 4);
        unsafe { src.write_volatile(MARKER) };
        let result = ctx.submit_and_wait(|vk, cmd| unsafe {
            vk.cmd_copy_buffer(
                cmd,
                self.buffer,
                self.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: PROBE_PAGE as u64,
                    size: 4,
                }],
            );
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            vk.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        });
        // SAFETY: only inspect and clear the words after successful queue completion.
        let passed = unsafe {
            let mut ok = false;
            if result.is_ok() {
                ok = dst.read_volatile() == MARKER;
                src.write_volatile(0);
                dst.write_volatile(0);
            }
            libc::munmap(ptr, PROBE_PAGE * 2);
            ok
        };
        result?;
        if !passed {
            return Err("DMA-BUF CPU/GPU coherence check failed".into());
        }
        Ok(())
    }
}

impl Drop for ImportedRam {
    fn drop(&mut self) {
        // SAFETY: the owner retires all uses before dropping the import. Vulkan
        // accepts a null memory handle when initialization failed before import.
        unsafe {
            self.device.device.destroy_buffer(self.buffer, None);
            self.device.device.free_memory(self.memory, None);
        }
    }
}
