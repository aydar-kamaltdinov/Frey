// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Stores resolved pixels in guest memory on the GPU, as the console's copy does: packed into
//! the destination format, tiled and endian-swapped by a compute pass, in the submission that
//! resolved them. The title may read them when the GPU's fence says so; nobody has to guess
//! which resolves the CPU will read, or stop it at the page.

use ash::vk;

use crate::buffer_compute::{Binding, BufferCompute, Region};

const SPIRV: &[u8] = include_bytes!("resolve_store/store.spv");

/// Invocations of a work group each way (`store.comp`)
const GROUP_SIDE: u32 = 8;
const WORD_BYTES: u32 = 4;
const PUSH_WORDS: usize = 13;
const PUSH_BYTES: u32 = PUSH_WORDS as u32 * WORD_BYTES;
/// Pairs of a source buffer and a window of guest memory
const MAX_SETS: u32 = 256;

pub(crate) struct ResolveStore(BufferCompute<2>);

/// One rectangle of a surface (`store.comp`)
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pass {
    /// First word of the rectangle's texels in the source, rows without gaps
    pub source_word: u32,
    /// First word of the surface in the target region
    pub target_word: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    /// Texels of a surface row: a multiple of 32, as the console's are
    pub pitch: u32,
    /// Bytes of a texel in the image and in guest memory
    pub image_bytes: u32,
    pub guest_bytes: u32,
    pub format: u32,
    pub endian: u32,
    pub tiled: bool,
    /// Red and blue exchanged
    pub swap: bool,
}

impl Pass {
    /// Work groups: an invocation for each guest word a row of the rectangle touches
    fn groups(&self) -> (u32, u32) {
        let words = if self.guest_bytes < WORD_BYTES {
            let texels = WORD_BYTES / self.guest_bytes;
            (self.x + self.width).div_ceil(texels) - self.x / texels
        } else {
            self.width * (self.guest_bytes / WORD_BYTES)
        };
        (words.div_ceil(GROUP_SIDE), self.height.div_ceil(GROUP_SIDE))
    }

    fn push_bytes(&self) -> [u8; PUSH_BYTES as usize] {
        let push: [u32; PUSH_WORDS] = [
            self.source_word,
            self.target_word,
            self.x,
            self.y,
            self.width,
            self.height,
            self.pitch,
            self.image_bytes,
            self.guest_bytes.trailing_zeros(),
            self.format,
            self.endian,
            self.tiled as u32,
            self.swap as u32,
        ];
        let mut bytes = [0; PUSH_BYTES as usize];
        for (place, word) in bytes.chunks_exact_mut(WORD_BYTES as usize).zip(push) {
            place.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }
}

impl ResolveStore {
    pub(crate) fn new(device: &ash::Device, cache: vk::PipelineCache) -> Option<Self> {
        BufferCompute::with_sets(device, cache, SPIRV, PUSH_BYTES, MAX_SETS).map(Self)
    }

    /// What the recording thread needs to store `pass` from `source` into `target`. The caller
    /// orders the source's writes before it and the stored words after it.
    pub(crate) fn prepare(
        &mut self,
        device: &ash::Device,
        source: Region,
        target: Region,
        pass: Pass,
    ) -> Option<impl FnOnce(&ash::Device, vk::CommandBuffer) + Send + 'static> {
        let binding: Binding = self.0.bindings(device, [source, target])?;
        Some(move |device: &ash::Device, command: vk::CommandBuffer| {
            let (columns, rows) = pass.groups();
            // SAFETY: outside rendering; both buffers live until the submission ends
            unsafe {
                let layout = binding.bind(device, command);
                let stage = vk::ShaderStageFlags::COMPUTE;
                device.cmd_push_constants(command, layout, stage, 0, &pass.push_bytes());
                device.cmd_dispatch(command, columns, rows, 1);
            }
        })
    }

    pub(crate) fn destroy(&self, device: &ash::Device) {
        self.0.destroy(device);
    }
}

#[cfg(test)]
#[path = "resolve_store/tests.rs"]
mod tests;
