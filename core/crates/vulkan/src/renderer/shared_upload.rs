// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Early compute reads have a reserved source in the upload slot. Only
//! a CPU write before submission needs that space populated with a snapshot.
use super::*;
use crate::{buffer_compute::Region, submission_slot::DmaUpload, texture_decode::Pass};
use frey_gpu::bus::GpuBus;

impl VulkanRenderer {
    pub(super) fn borrow_words(
        &mut self,
        bus: &dyn GpuBus,
        address: u32,
        passes: impl AsRef<[Pass]> + Send + 'static,
    ) -> Option<DmaUpload> {
        self.prepare_guest_pass(bus, address, passes, self.slot.upload.handle())
    }

    fn prepare_guest_pass(
        &mut self,
        bus: &dyn GpuBus,
        address: u32,
        passes: impl AsRef<[Pass]> + Send + 'static,
        target: ash::vk::Buffer,
    ) -> Option<DmaUpload> {
        let pass = *passes.as_ref().first()?;
        if address % 4 != 0 || pass.words == 0 {
            return None;
        }
        let (ram, id) = self.guest_ram.as_ref()?;
        let bytes = pass.words.checked_mul(4)?;
        let region = Region::guest(ram.buffer(), address, address.checked_add(bytes)?)?;
        let read = bus.try_dma_read(id, address, bytes)?;
        let record = self.texture_decoder.as_mut()?.guest_pass(
            self.context.vk(),
            self.slot.upload.handle(),
            target,
            region,
            address,
            passes,
        )?;
        Some(DmaUpload {
            read,
            offset: u64::from(pass.source_word) * 4,
            record: Box::new(record),
        })
    }

    /// Only persistent cache entries already watch these pages for writes.
    /// Reserve a snapshot without flushing a partly prepared draw.
    pub(super) fn shared_vertices(
        &mut self,
        bus: &dyn GpuBus,
        address: u32,
        endian: u32,
        words: u32,
        target_word: u32,
    ) -> Option<()> {
        if self.guest_ram.is_none() || env_once!("FREY_CPU_VERTEX_UPLOAD").is_some() {
            return None;
        }
        let size = u64::from(words) * 4;
        let base = self.slot.upload.used();
        if base + size > crate::upload::UPLOAD_BYTES {
            return None;
        }
        let pass = Pass {
            cube_stride_words: None,
            source_word: (base / 4) as u32,
            target_word,
            blocks_x: words,
            blocks_y: 1,
            width: words,
            height: 1,
            format: 0,
            output: crate::texture_decode::Output::Vertex,
            tiled: false,
            tail: (0, 0),
            pitch_blocks: words,
            endian,
            words,
        };
        let upload =
            self.prepare_guest_pass(bus, address, [pass], self.vertex_cache_buffer.buffer)?;
        self.slot.upload.try_reserve(size, size)?;
        self.slot.dma_uploads.push(upload);
        Some(())
    }
}
