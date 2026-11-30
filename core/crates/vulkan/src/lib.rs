// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Frey's Vulkan renderer (Obsidian "Frey/10 GPU Xenos"): Xenos draws on the host GPU.
//!
//! - `device`: instance, device and queue (MoltenVK on macOS)
//! - `spirv`: the SPIR-V module builder
//! - `context`: buffers, images, one-time submissions
//! - `driver`: a Vulkan driver the user chose (Android: a HAL library loaded directly)
//! - `renderdoc`: RenderDoc captures of a guest frame

pub mod context;
pub mod copy;
pub mod depth_color;
pub mod device;
mod extents;
#[cfg(target_os = "android")]
pub mod driver;
mod frame_costs;
pub mod gamma;
mod geometry;
mod gpu_timing;
mod pass_timing;
mod host_allocator;
mod index_cache;
pub mod pipeline_cache;
mod interpreter;
mod pipeline_pool;
mod dynamic_state;
mod texture_cache_log;
mod texture_decode;
mod texture_sign;
mod mip_check;
mod pipeline_library;
mod pool_reset;
pub mod present;
mod recorder;
pub mod renderdoc;
pub mod renderer;
mod resolve_memory;
mod resolve_rect;
pub mod shader;
pub mod shared_memory;
pub mod spirv;
pub mod stall;
mod tessellation;
pub mod vertex_cache;
pub(crate) mod xenos_formats;

#[cfg(test)]
mod tests;
