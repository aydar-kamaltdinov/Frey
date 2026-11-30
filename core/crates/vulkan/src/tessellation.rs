// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Quad patches on the GPU's tessellator where the driver has tessellation shaders
//! (`Device::tessellation`; env FREY_HW_TESSELLATION=0 keeps the CPU's grids).
//!
//! Without it the CPU makes each quad patch's grid as an index list (`geometry::patch_grid`):
//! Fable II's terrain is ~3.1M indices a frame read by the GPU from ~11k patch values. With
//! it a draw has one index a patch, its cell (number << 5 | segments a side - 1,
//! `geometry::patch_cells`); the fixed vertex stage passes the cell on (`tessellation/
//! patch.vert`), the control stage cuts every edge and the inside into the cell's segments,
//! equally spaced (`patch.tesc`), and the title's vertex shader runs as the evaluation stage
//! with R0 = (patch number, u, v, 0) from the cell and the tessellation coordinate
//! (`shader::PATCH_HARDWARE`) — the same grid points and (u, v) as the CPU's lists.
//! Sources: Vulkan spec "Tessellation" (quads, equal spacing, the upper-left domain origin
//! that makes the grid's counter-clockwise corners clockwise, `shader.rs`).
//!
//! Turnip renders any pass that contains these stages in system memory. `FREY_TESS_PASS=1`
//! puts these draws in their own pass (`PassEnd::Tessellation` in `renderer`). Fable II
//! interleaves them with ordinary draws, and that split did not shorten the frame.

use ash::vk;

const VERTEX_SPIRV: &[u8] = include_bytes!("tessellation/patch.vert.spv");
const CONTROL_SPIRV: &[u8] = include_bytes!("tessellation/patch.tesc.spv");
/// Patches have one control point: the cell (`patch.vert`)
pub(crate) const CONTROL_POINTS: u32 = 1;
/// Bits of a cell below the patch number: segments a side - 1 (at most 32 segments)
pub(crate) const CELL_SEGMENT_BITS: u32 = 5;

/// The fixed stages' modules (handles only: copied into pipeline builds)
#[derive(Clone, Copy)]
pub(crate) struct PatchStages {
    pub vertex: vk::ShaderModule,
    pub control: vk::ShaderModule,
}

/// A patch's cell: its number and segments a side (1..=32)
pub(crate) fn cell(patch: u32, segments: u32) -> u32 {
    patch << CELL_SEGMENT_BITS | (segments - 1)
}

fn module(device: &ash::Device, bytes: &[u8]) -> Result<vk::ShaderModule, vk::Result> {
    let code: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().expect("4 bytes")))
        .collect();
    // SAFETY: validated SPIR-V (`tessellation/build.sh`); destroyed in `destroy`
    unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }
}

impl PatchStages {
    pub(crate) fn new(device: &ash::Device) -> Result<Self, vk::Result> {
        let vertex = module(device, VERTEX_SPIRV)?;
        match module(device, CONTROL_SPIRV) {
            Ok(control) => Ok(Self { vertex, control }),
            Err(error) => {
                // SAFETY: made above, used by nothing yet
                unsafe { device.destroy_shader_module(vertex, None) };
                Err(error)
            }
        }
    }

    /// No pipeline is being made with them any more
    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the caller guarantees no build uses the modules
        unsafe {
            device.destroy_shader_module(self.vertex, None);
            device.destroy_shader_module(self.control, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_keep_number_and_segments() {
        let c = cell(1234, 16);
        assert_eq!(c >> CELL_SEGMENT_BITS, 1234);
        assert_eq!((c & 31) + 1, 16);
        assert_eq!(cell(0, 32) & 31, 31);
    }
}
