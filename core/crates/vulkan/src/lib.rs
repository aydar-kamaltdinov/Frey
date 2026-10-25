//! Frey's Vulkan renderer (Obsidian "Frey/10 GPU Xenos"): Xenos draws on the host GPU.
//!
//! - `device`: instance, device and queue (from Loki; MoltenVK on macOS)
//! - `spirv`: the SPIR-V module builder (from Loki)
//! - `context`: buffers, images, one-time submissions

pub mod context;
pub mod device;
pub mod renderer;
pub mod shader;
pub mod spirv;

#[cfg(test)]
mod tests;
