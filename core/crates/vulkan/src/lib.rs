//! Frey's Vulkan renderer (Obsidian "Frey/10 GPU Xenos"): Xenos draws on the host GPU.
//!
//! - `device`: instance, device and queue (from Loki; MoltenVK on macOS)
//! - `spirv`: the SPIR-V module builder (from Loki)
//! - `context`: buffers, images, one-time submissions
//! - `renderdoc`: RenderDoc captures of a guest frame (from Loki)

pub mod context;
pub mod device;
pub mod renderdoc;
pub mod renderer;
pub mod shader;
pub mod spirv;

#[cfg(test)]
mod tests;
