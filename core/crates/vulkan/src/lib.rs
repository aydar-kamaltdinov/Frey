//! Frey's Vulkan renderer (Obsidian "Frey/10 GPU Xenos"): Xenos draws on the host GPU.
//!
//! - `device`: instance, device and queue (from Loki; MoltenVK on macOS)
//! - `spirv`: the SPIR-V module builder (from Loki)
//! - `context`: buffers, images, one-time submissions
//! - `driver`: a Vulkan driver the user chose (Android: a HAL library loaded directly)
//! - `renderdoc`: RenderDoc captures of a guest frame (from Loki)

pub mod context;
pub mod copy;
pub mod depth_color;
pub mod device;
#[cfg(target_os = "android")]
pub mod driver;
pub mod gamma;
pub mod pipeline_cache;
pub mod present;
pub mod renderdoc;
pub mod renderer;
mod resolve_rect;
pub mod shader;
pub mod spirv;
pub mod vertex_cache;

#[cfg(test)]
mod tests;
