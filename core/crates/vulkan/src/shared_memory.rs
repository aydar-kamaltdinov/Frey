// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Placed Vulkan memory (`VK_EXT_map_memory_placed` + `vkMapMemory2`):
//! guest memory shared with Turnip on Adreno.
//!
//! Allocates `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` `VkDeviceMemory` and maps it at a
//! caller-chosen host address with `VK_MEMORY_MAP_PLACED_BIT_EXT`. Every page is touched right
//! after mapping to work around KGSL's fault handler bug after `mprotect` splits (verified at
//! startup by `startup_check`).

use std::sync::Mutex;

use ash::vk;

use crate::device::Device;

/// Bytes of one placed memory piece (32 MiB).
pub const PIECE_BYTES: u64 = 32 << 20;

/// Places pieces of host-cached, coherent Vulkan memory at chosen host addresses.
pub struct SharedMemory<'a> {
    device: &'a Device,
    map_memory2: vk::PFN_vkMapMemory2KHR,
    memory_type: u32,
    pieces: Mutex<std::collections::BTreeMap<u64, vk::DeviceMemory>>,
}

impl<'a> SharedMemory<'a> {
    /// Creates a placed-memory allocator on devices supporting `VK_EXT_map_memory_placed` and
    /// a `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` memory type, after verifying `mprotect`
    /// split coherence with `startup_check`.
    pub fn new(device: &'a Device, command_pool: vk::CommandPool) -> Result<Self, String> {
        let map_memory2 = device
            .map_memory2
            .ok_or_else(|| "no placed memory maps on this device".to_string())?;
        let probe = vk::BufferCreateInfo::default()
            .size(PIECE_BYTES)
            .usage(buffer_usage());
        // SAFETY: valid device and create info; destroyed immediately below
        let buffer = unsafe { device.device.create_buffer(&probe, None) }
            .map_err(|e| format!("probe buffer: {e:?}"))?;
        // SAFETY: valid buffer handle
        let bits = unsafe { device.device.get_buffer_memory_requirements(buffer) }.memory_type_bits;
        // SAFETY: buffer not bound or used
        unsafe { device.device.destroy_buffer(buffer, None) };
        let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let memory_type = device.memory_type(bits, wanted).ok_or_else(|| {
            "no host-visible, coherent, cached memory type for buffers".to_string()
        })?;
        let shared = Self {
            device,
            map_memory2,
            memory_type,
            pieces: Mutex::new(std::collections::BTreeMap::new()),
        };
        shared.startup_check(command_pool)?;
        Ok(shared)
    }

    /// Allocates a piece of `bytes` and maps it over the caller's reservation at `host`.
    pub fn place(&self, host: u64, bytes: u64) -> Result<vk::DeviceMemory, vk::Result> {
        let memory = self.place_memory(host, bytes)?;
        self.pieces
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(host, memory);
        Ok(memory)
    }

    /// The Vulkan memory type used for placed pieces.
    pub fn memory_type(&self) -> u32 {
        self.memory_type
    }

    fn place_memory(&self, host: u64, bytes: u64) -> Result<vk::DeviceMemory, vk::Result> {
        let align = self.device.min_placed_memory_map_alignment.max(4096);
        if host % align != 0 || bytes % align != 0 {
            return Err(vk::Result::ERROR_MEMORY_MAP_FAILED);
        }
        let device = &self.device.device;
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(bytes)
            .memory_type_index(self.memory_type);
        // SAFETY: valid device and allocate info
        let memory = unsafe { device.allocate_memory(&allocate, None) }?;
        let mut placed = vk::MemoryMapPlacedInfoEXT::default().placed_address(host as *mut _);
        let map = vk::MemoryMapInfoKHR::default()
            .flags(vk::MemoryMapFlags::PLACED_EXT)
            .memory(memory)
            .offset(0)
            .size(vk::WHOLE_SIZE)
            .push_next(&mut placed);
        let mut pointer = std::ptr::null_mut();
        // SAFETY: valid memory; caller owns the address reservation at `host`
        let result = unsafe { (self.map_memory2)(device.handle(), &map, &mut pointer) };
        if result != vk::Result::SUCCESS || pointer as u64 != host {
            // SAFETY: mapping failed; memory is not used
            unsafe { device.free_memory(memory, None) };
            return Err(if result == vk::Result::SUCCESS {
                vk::Result::ERROR_MEMORY_MAP_FAILED
            } else {
                result
            });
        }
        touch_pages(host, bytes);
        Ok(memory)
    }

    /// Verifies that placed memory stays coherent between CPU and GPU after an `mprotect`
    /// split (KGSL fault-handler check). Runs before GPU work starts using `command_pool`.
    fn startup_check(&self, command_pool: vk::CommandPool) -> Result<(), String> {
        #[cfg(not(unix))]
        {
            let _ = command_pool;
            return Err("placed memory startup check requires unix mmap".into());
        }
        #[cfg(unix)]
        {
            const BYTES: u64 = 4 << 20;
            let align = self.device.min_placed_memory_map_alignment.max(4096);
            let reserve_bytes = BYTES + align;
            let device = &self.device.device;
            // SAFETY: fresh anonymous reservation large enough to align to `minPlacedMemoryMapAlignment`
            let raw = unsafe {
                libc_mmap(
                    std::ptr::null_mut(),
                    reserve_bytes as usize,
                    0,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                    -1,
                    0,
                )
            } as u64;
            if raw == u64::MAX {
                return Err("no address range for placed memory check".into());
            }
            let host = (raw + align - 1) & !(align - 1);
            let memory = match self.place_memory(host, BYTES) {
                Ok(memory) => memory,
                Err(e) => {
                    // SAFETY: probe reservation
                    unsafe { libc_munmap(raw as *mut _, reserve_bytes as usize) };
                    return Err(format!("placed memory map failed: {e:?}"));
                }
            };
            let info = vk::BufferCreateInfo::default()
                .size(BYTES)
                .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST);
            // SAFETY: valid device and buffer info
            let buffer = unsafe { device.create_buffer(&info, None) }
                .map_err(|e| format!("check buffer: {e:?}"))?;
            // SAFETY: binding placed memory of a compatible type
            unsafe { device.bind_buffer_memory(buffer, memory, 0) }
                .map_err(|e| format!("bind check buffer: {e:?}"))?;
            // Split the mapping with mprotect (as guest page watches do)
            // SAFETY: page inside our placed mapping
            let split = unsafe {
                libc_mprotect((host + (1 << 20)) as *mut _, 4096, 1) == 0
                    && libc_mprotect((host + (1 << 20)) as *mut _, 4096, 3) == 0
            };
            if !split {
                unsafe {
                    device.destroy_buffer(buffer, None);
                    libc_munmap(raw as *mut _, reserve_bytes as usize);
                    device.free_memory(memory, None);
                }
                return Err("mprotect failed on placed memory".into());
            }
            let words = 16384 / 4;
            let value = |offset: u64| 0xa500_0000u32 ^ (offset / 4) as u32;
            // SAFETY: inside the placed 4 MiB mapping
            let all =
                unsafe { std::slice::from_raw_parts_mut(host as *mut u32, (BYTES / 4) as usize) };
            let from = (3 << 20) / 4;
            for i in 0..words {
                all[from + i] = value((3 << 20) | (4 * i as u64));
            }
            // SAFETY: synchronous one-time probe on the graphics queue
            unsafe {
                let command = device
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(command_pool)
                            .command_buffer_count(1),
                    )
                    .map_err(|e| format!("{e:?}"))?[0];
                device
                    .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
                    .map_err(|e| format!("{e:?}"))?;
                device.cmd_fill_buffer(command, buffer, 2 << 20, 16384, 0x7777_7777);
                device.cmd_copy_buffer(
                    command,
                    buffer,
                    buffer,
                    &[vk::BufferCopy {
                        src_offset: 3 << 20,
                        dst_offset: (3 << 20) + (512 << 10),
                        size: 16384,
                    }],
                );
                let to_host = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                device.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[to_host],
                    &[],
                    &[],
                );
                device
                    .end_command_buffer(command)
                    .map_err(|e| format!("{e:?}"))?;
                let fence = device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .map_err(|e| format!("{e:?}"))?;
                let commands = [command];
                device
                    .queue_submit(
                        self.device.queue.lock().handle,
                        &[vk::SubmitInfo::default().command_buffers(&commands)],
                        fence,
                    )
                    .map_err(|e| format!("{e:?}"))?;
                device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|e| format!("{e:?}"))?;
                device.destroy_fence(fence, None);
                device.free_command_buffers(command_pool, &commands);
                device.destroy_buffer(buffer, None);
            }
            let fill = (2 << 20) / 4;
            let fill_right = all[fill..fill + words].iter().all(|&w| w == 0x7777_7777);
            let to = ((3 << 20) + (512 << 10)) / 4;
            let copy_right = (0..words).all(|i| all[to + i] == value((3 << 20) | (4 * i as u64)));
            // SAFETY: probe reservation no longer used
            unsafe {
                libc_munmap(raw as *mut _, reserve_bytes as usize);
                device.free_memory(memory, None);
            }
            if fill_right && copy_right {
                Ok(())
            } else {
                Err(format!(
                    "placed memory coherence check failed after mprotect split (gpu_fill={fill_right}, cpu_copy={copy_right})"
                ))
            }
        }
    }
}

/// Touches every 4 KiB page of `[host, host + bytes)` immediately so KGSL populates pages
/// before any `mprotect` split.
fn touch_pages(host: u64, bytes: u64) {
    for page in (0..bytes).step_by(4096) {
        // SAFETY: inside a freshly mapped readable region
        unsafe { std::ptr::read_volatile((host + page) as *const u8) };
    }
}

pub(crate) fn buffer_usage() -> vk::BufferUsageFlags {
    vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
}

#[cfg(unix)]
const MAP_PRIVATE: i32 = 0x02;
#[cfg(target_os = "macos")]
const MAP_ANONYMOUS: i32 = 0x1000;
#[cfg(all(unix, not(target_os = "macos")))]
const MAP_ANONYMOUS: i32 = 0x20;
#[cfg(target_os = "macos")]
const MAP_NORESERVE: i32 = 0x40;
#[cfg(all(unix, not(target_os = "macos")))]
const MAP_NORESERVE: i32 = 0x4000;

#[cfg(unix)]
extern "C" {
    #[link_name = "mmap"]
    fn libc_mmap(
        addr: *mut core::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut core::ffi::c_void;
    #[link_name = "mprotect"]
    fn libc_mprotect(addr: *mut core::ffi::c_void, len: usize, prot: i32) -> i32;
    #[link_name = "munmap"]
    fn libc_munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
}
