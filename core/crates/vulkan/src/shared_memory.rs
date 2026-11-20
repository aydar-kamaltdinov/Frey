//! Placed Vulkan memory (`VK_EXT_map_memory_placed` + `vkMapMemory2`), adapted from Loki's
//! shared guest memory path for Turnip on Adreno.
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
        let memory_type = device
            .memory_type(bits, wanted)
            .ok_or_else(|| "no host-visible, coherent, cached memory type for buffers".to_string())?;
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
            let all = unsafe { std::slice::from_raw_parts_mut(host as *mut u32, (BYTES / 4) as usize) };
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
                device.end_command_buffer(command).map_err(|e| format!("{e:?}"))?;
                let fence = device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .map_err(|e| format!("{e:?}"))?;
                let commands = [command];
                device
                    .queue_submit(
                        self.device.queue,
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

/// Imported guest physical RAM (`VK_EXT_external_memory_host`): zero-copy GPU view over
/// `Fastmem::physical()` (e.g. 512 MiB `memfd`) without changing `Fastmem`'s virtual windows.
pub struct HostGuestMemory {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
}

impl HostGuestMemory {
    /// Imports host allocation `[ptr, ptr + size)` as a `STORAGE_BUFFER` and verifies with a
    /// non-destructive GPU readback that the GPU reads the exact same bytes as the CPU.
    pub fn import(device: &Device, ptr: *const u8, size: usize) -> Result<Self, String> {
        let ext = device
            .external_memory_host
            .as_ref()
            .ok_or_else(|| "VK_EXT_external_memory_host is not enabled".to_string())?;
        let align = device.min_imported_host_pointer_alignment.max(4096);
        let addr = ptr as u64;
        let size_u64 = size as u64;
        if size_u64 == 0 || addr % align != 0 || size_u64 % align != 0 {
            return Err(format!(
                "host pointer {addr:#x} / size {size_u64:#x} not aligned to {align:#x}"
            ));
        }
        let mut ext_buffer = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let buffer_info = vk::BufferCreateInfo::default()
            .size(size_u64)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_buffer);
        // SAFETY: valid device and external buffer create info
        let buffer = unsafe { device.device.create_buffer(&buffer_info, None) }
            .map_err(|e| format!("create external buffer: {e:?}"))?;
        // SAFETY: valid buffer handle
        let reqs = unsafe { device.device.get_buffer_memory_requirements(buffer) };
        let mut host_props = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: valid external_memory_host device and page-aligned host pointer
        // (ash 0.38 has no wrapper for this call, only the raw function pointer)
        if let Err(e) = unsafe {
            (ext.fp().get_memory_host_pointer_properties_ext)(
                ext.device(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                ptr as *const std::ffi::c_void,
                &mut host_props,
            )
        }
        .result()
        {
            unsafe { device.device.destroy_buffer(buffer, None) };
            return Err(format!("get_memory_host_pointer_properties: {e:?}"));
        }
        let type_bits = reqs.memory_type_bits & host_props.memory_type_bits;
        let memory_type = device
            .memory_type(
                type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .ok_or_else(|| {
                unsafe { device.device.destroy_buffer(buffer, None) };
                format!(
                    "no coherent host-visible memory type for host import (bits={type_bits:#x})"
                )
            })?;
        let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
            .host_pointer(ptr as *mut std::ffi::c_void);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size.max(size_u64))
            .memory_type_index(memory_type)
            .push_next(&mut import_info);
        // SAFETY: valid allocate info importing caller's live host mapping
        let memory = match unsafe { device.device.allocate_memory(&alloc_info, None) } {
            Ok(memory) => memory,
            Err(e) => {
                unsafe { device.device.destroy_buffer(buffer, None) };
                return Err(format!("allocate imported host memory: {e:?}"));
            }
        };
        // SAFETY: buffer and imported memory are compatible
        if let Err(e) = unsafe { device.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                device.device.destroy_buffer(buffer, None);
                device.device.free_memory(memory, None);
            }
            return Err(format!("bind imported host memory: {e:?}"));
        }
        let imported = Self {
            buffer,
            memory,
            size: size_u64,
        };
        if let Err(e) = imported.verify_readback(device, ptr) {
            imported.destroy(device);
            return Err(e);
        }
        Ok(imported)
    }

    /// Non-destructive startup check: copies 64 bytes from the imported guest RAM buffer into a
    /// small staging buffer on the GPU and verifies they match the CPU slice byte-for-byte.
    fn verify_readback(&self, device: &Device, ptr: *const u8) -> Result<(), String> {
        const CHECK_BYTES: u64 = 64;
        let vk_dev = &device.device;
        let staging_info = vk::BufferCreateInfo::default()
            .size(CHECK_BYTES)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid device and create info
        let staging = unsafe { vk_dev.create_buffer(&staging_info, None) }
            .map_err(|e| format!("readback buffer: {e:?}"))?;
        let reqs = unsafe { vk_dev.get_buffer_memory_requirements(staging) };
        let Some(mem_type) = device.memory_type(
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ) else {
            unsafe { vk_dev.destroy_buffer(staging, None) };
            return Err("no coherent memory type for host-import check".into());
        };
        let staging_mem = unsafe {
            vk_dev.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(reqs.size)
                    .memory_type_index(mem_type),
                None,
            )
        }
        .map_err(|e| {
            unsafe { vk_dev.destroy_buffer(staging, None) };
            format!("readback memory: {e:?}")
        })?;
        if let Err(e) = unsafe { vk_dev.bind_buffer_memory(staging, staging_mem, 0) } {
            unsafe {
                vk_dev.destroy_buffer(staging, None);
                vk_dev.free_memory(staging_mem, None);
            }
            return Err(format!("bind readback buffer: {e:?}"));
        }
        let result = (|| -> Result<(), String> {
            // SAFETY: dedicated one-shot command pool so this probe never races with the
            // recording thread's pool.
            unsafe {
                let pool = vk_dev
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                            .queue_family_index(device.queue_family),
                        None,
                    )
                    .map_err(|e| format!("readback command pool: {e:?}"))?;
                let cmd = match vk_dev.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                ) {
                    Ok(cmds) => cmds[0],
                    Err(e) => {
                        vk_dev.destroy_command_pool(pool, None);
                        return Err(format!("{e:?}"));
                    }
                };
                let submit_res = (|| -> Result<(), String> {
                    vk_dev
                        .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                        .map_err(|e| format!("{e:?}"))?;
                    vk_dev.cmd_copy_buffer(
                        cmd,
                        self.buffer,
                        staging,
                        &[vk::BufferCopy {
                            src_offset: 0,
                            dst_offset: 0,
                            size: CHECK_BYTES,
                        }],
                    );
                    let to_host = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ);
                    vk_dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[to_host],
                        &[],
                        &[],
                    );
                    vk_dev.end_command_buffer(cmd).map_err(|e| format!("{e:?}"))?;
                    let fence = vk_dev
                        .create_fence(&vk::FenceCreateInfo::default(), None)
                        .map_err(|e| format!("{e:?}"))?;
                    let cmds = [cmd];
                    let submit = vk_dev.queue_submit(
                        device.queue,
                        &[vk::SubmitInfo::default().command_buffers(&cmds)],
                        fence,
                    );
                    if let Err(e) = submit {
                        vk_dev.destroy_fence(fence, None);
                        return Err(format!("{e:?}"));
                    }
                    let wait = vk_dev.wait_for_fences(&[fence], true, u64::MAX);
                    vk_dev.destroy_fence(fence, None);
                    wait.map_err(|e| format!("{e:?}"))
                })();
                vk_dev.destroy_command_pool(pool, None);
                submit_res?;
                let mapped = vk_dev
                    .map_memory(staging_mem, 0, CHECK_BYTES, vk::MemoryMapFlags::empty())
                    .map_err(|e| format!("{e:?}"))?;
                let gpu_bytes = std::slice::from_raw_parts(mapped.cast::<u8>(), CHECK_BYTES as usize);
                let cpu_bytes = std::slice::from_raw_parts(ptr, CHECK_BYTES as usize);
                let matches = gpu_bytes == cpu_bytes;
                vk_dev.unmap_memory(staging_mem);
                if matches {
                    Ok(())
                } else {
                    Err("host-imported guest RAM readback mismatch".into())
                }
            }
        })();
        // SAFETY: staging resources no longer used after fence wait
        unsafe {
            vk_dev.destroy_buffer(staging, None);
            vk_dev.free_memory(staging_mem, None);
        }
        result
    }

    /// Destroys the Vulkan buffer and frees the imported memory object (leaving the caller's
    /// host allocation untouched, per `VK_EXT_external_memory_host`).
    pub fn destroy(&self, device: &Device) {
        // SAFETY: called on renderer teardown after device_wait_idle
        unsafe {
            device.device.destroy_buffer(self.buffer, None);
            device.device.free_memory(self.memory, None);
        }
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
