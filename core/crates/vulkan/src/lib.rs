// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Frey's Vulkan renderer (Obsidian "Frey/10 GPU Xenos"): Xenos draws on the host GPU.
//!
//! - `device`: instance, device and queue (MoltenVK on macOS)
//! - `spirv`: the SPIR-V module builder
//! - `context`: buffers, images, one-time submissions
//! - `driver`: a Vulkan driver the user chose (Android: a HAL library loaded directly)
//! - `renderdoc`: RenderDoc captures of a guest frame

mod buffer_compute;
mod constant_blocks;
pub mod context;
pub mod copy;
pub mod depth_color;
pub mod device;
#[cfg_attr(not(target_os = "android"), path = "dma_buf/host_memory.rs")]
pub mod dma_buf;
#[cfg(target_os = "android")]
pub mod driver;
mod dynamic_state;
mod edram_transfer;
mod extents;
mod frame_costs;
pub mod gamma;
mod geometry;
mod geometry_state;
mod gpu_timing;
mod guest_data;
mod helper_compile;
mod host_allocator;
mod index_cache;
mod interpreter;
mod memory_copy;
mod mip_check;
mod pass_timing;
pub mod pipeline_cache;
mod pipeline_library;
mod pipeline_pool;
mod pool_reset;
mod position_bounds;
pub mod present;
mod recorder;
pub mod renderdoc;
pub mod renderer;
mod resolve_memory;
mod resolve_rect;
mod resolve_store;
mod sampler_cache;
pub mod shader;
mod shader_analysis;
pub mod shader_dump;
mod shader_module;
mod shader_part_bench;
pub mod shared_memory;
mod slot_descriptors;
mod sparse_texture;
pub mod spirv;
pub mod stall;
mod submission_slot;
mod tessellation;
mod texture_cache_log;
mod texture_cpu;
mod texture_decode;
mod texture_descriptors;
mod texture_flushes;
mod texture_sign;
mod upload;
pub mod vertex_cache;
pub mod vertex_index_reach;
pub(crate) mod xenos_formats;

#[cfg(test)]
mod tests;
