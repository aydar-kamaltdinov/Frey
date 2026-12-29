// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Pack a requested resolve directly into shared RAM. The regular writeback queue
//! keeps the pages protected through completion of the compute pass.

use super::writeback::{covered_pages, ResolveWriteback};
use super::{PassEnd, VulkanRenderer};
use crate::buffer_compute::Region;
use crate::context::{layers, texel_bytes, Buffer};
use crate::resolve_memory::{Layout, Ranges};
use crate::resolve_store::{Pass, ResolveStore};
use crate::xenos_formats::RESOLVE_SWAP_RED_BLUE;
use ash::vk;
use frey_gpu::bus::GpuBus;
use frey_gpu::tiling::TILE;

const WORD_BYTES: u32 = 4;
/// Texels start at a multiple of the widest one
const SCRATCH_GRANULE: u64 = 1 << 20;
pub(super) struct GuestStores {
    store: ResolveStore,
    /// Texels between the image and guest RAM: the queue runs one store after another
    scratch: Option<Buffer>,
    /// Outgrown ones: submissions and descriptor sets still name them
    outgrown: Vec<Buffer>,
    stores: u64,
    bytes: u64,
}

impl GuestStores {
    pub(super) fn new(context: &crate::context::Context) -> Option<Self> {
        Some(Self {
            store: ResolveStore::new(context.vk(), vk::PipelineCache::null())?,
            scratch: None,
            outgrown: Vec::new(),
            stores: 0,
            bytes: 0,
        })
    }

    fn scratch(&mut self, context: &crate::context::Context, bytes: u64) -> Result<Region, String> {
        if !self.scratch.as_ref().is_some_and(|b| b.size >= bytes) {
            let usage = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER;
            let size = bytes.next_power_of_two().max(SCRATCH_GRANULE);
            let grown = context
                .buffer(size, usage, false)
                .map_err(|e| e.to_string())?;
            self.outgrown.extend(self.scratch.replace(grown));
        }
        let buffer = self.scratch.as_ref().expect("just made");
        Ok(Region {
            buffer: buffer.buffer,
            offset: 0,
            range: buffer.size,
        })
    }

    pub(super) fn report(&self) -> String {
        format!(
            "\n  resolves stored in guest RAM by the GPU: {} ({:.1} MiB)",
            self.stores,
            self.bytes as f64 / f64::from(1 << 20),
        )
    }

    pub(super) fn destroy(&mut self, context: &crate::context::Context) {
        self.store.destroy(context.vk());
        for buffer in self.outgrown.drain(..).chain(self.scratch.take()) {
            context.destroy_buffer(&buffer);
        }
    }
}

impl VulkanRenderer {
    /// A single dispatch may write only the owned texels, and must cover
    /// all of them. Scattered pages and older CPU copies use staging.
    pub(super) fn store_resolve(
        &mut self,
        bus: &dyn GpuBus,
        address: u32,
        wb: ResolveWriteback,
    ) -> Result<bool, String> {
        if self.guest_stores.is_none() {
            return Ok(false);
        }
        let resolved = &self.resolved[&address];
        let Some(area) = wb.owned_area(resolved.memory, &resolved.pending_readback) else {
            return Ok(false);
        };
        let (start, end) = {
            let mut pages = covered_pages(&resolved.pending_readback);
            let (Some(span), None) = (pages.next(), pages.next()) else {
                return Ok(false);
            };
            span
        };
        if self.staged_overlap(start, end) || !bus.can_store_resolve(start, end - start) {
            return Ok(false);
        }
        let stores = self.guest_stores.as_mut().expect("checked above");
        let ram = self.guest_ram.as_ref().map(|(ram, _)| ram.buffer());
        // Guest RAM holds the packed 24:8 word, not the depth that textures sample
        let packed = self
            .packed_depth
            .get(&address)
            .filter(|packed| packed.version == resolved.version);
        let image = &packed.unwrap_or(resolved).image;
        let (image_bytes, pitch) = (texel_bytes(image.format), image.width);
        let (image, aspect) = (image.image, image.aspect);
        let is_packed = packed.is_some();
        let extent = area.extent;
        let Some(target) = ram.and_then(|ram| Region::guest(ram, address, end)) else {
            return Ok(false);
        };
        let texels = u64::from(extent.width) * u64::from(extent.height);
        let source = stores.scratch(&self.context, texels * u64::from(image_bytes))?;
        let pass = Pass {
            source_word: 0,
            target_word: ((u64::from(address) - target.offset) / u64::from(WORD_BYTES)) as u32,
            x: area.offset.x as u32,
            y: area.offset.y as u32,
            width: extent.width,
            height: extent.height,
            pitch,
            image_bytes,
            guest_bytes: wb.guest_bytes,
            format: (wb.info >> 7) & 0x3F,
            endian: wb.info & 3,
            tiled: wb.info & (1 << 3) == 0,
            swap: wb.info & RESOLVE_SWAP_RED_BLUE != 0,
        };
        let dispatch = stores
            .store
            .prepare(self.context.vk(), source, target, pass)
            .ok_or("no descriptor set to store a resolve")?;
        // All fallible setup is done. On cancellation the dispatch is unused,
        // its descriptor remains cached with the buffers, and staging can
        // still deliver the pages the guest kept.
        if !bus.claim_gpu_writeback(start, end - start) {
            return Ok(false);
        }
        stores.stores += 1;
        stores.bytes += texels * u64::from(wb.guest_bytes);

        self.end_pass(PassEnd::Resolve);
        self.mark(|| crate::pass_timing::GUEST_STORE.into());
        let pixels = match is_packed {
            true => self.packed_depth.get_mut(&address),
            false => self.resolved.get_mut(&address),
        };
        let layout = std::mem::replace(
            &mut pixels.expect("just seen").layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        self.resolved_states += 1;
        let transfer = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        self.rec.barrier(image, aspect, layout, transfer);
        let copy = vk::BufferImageCopy::default()
            .image_offset(vk::Offset3D {
                x: area.offset.x,
                y: area.offset.y,
                z: 0,
            })
            .image_extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .image_subresource(layers(vk::ImageAspectFlags::COLOR));
        self.rec.commands(move |device, command| {
            use vk::{AccessFlags as Access, PipelineStageFlags as Stage};
            let barrier = |from: (Stage, Access), to: (Stage, Access)| {
                let access = vk::MemoryBarrier::default()
                    .src_access_mask(from.1)
                    .dst_access_mask(to.1);
                // SAFETY: outside rendering
                unsafe {
                    let none = vk::DependencyFlags::empty();
                    device.cmd_pipeline_barrier(command, from.0, to.0, none, &[access], &[], &[]);
                }
            };
            // Reuse scratch after the last dispatch. The compute shader writes
            // only texels, leaving holes in the last row of tiles untouched.
            barrier(
                (Stage::COMPUTE_SHADER | Stage::TRANSFER, Access::empty()),
                (Stage::TRANSFER, Access::TRANSFER_WRITE),
            );
            // SAFETY: the image is in TRANSFER_SRC_OPTIMAL; the scratch holds the rectangle
            unsafe {
                device.cmd_copy_image_to_buffer(command, image, transfer, source.buffer, &[copy]);
            }
            barrier(
                (Stage::TRANSFER, Access::TRANSFER_WRITE),
                (
                    Stage::COMPUTE_SHADER,
                    Access::SHADER_READ | Access::SHADER_WRITE,
                ),
            );
            dispatch(device, command);
            barrier(
                (
                    Stage::COMPUTE_SHADER | Stage::TRANSFER,
                    Access::SHADER_WRITE | Access::TRANSFER_WRITE,
                ),
                (
                    Stage::HOST | Stage::COMPUTE_SHADER | Stage::TRANSFER,
                    Access::HOST_READ
                        | Access::SHADER_READ
                        | Access::SHADER_WRITE
                        | Access::TRANSFER_READ,
                ),
            );
        });
        self.rec.barrier(
            image,
            aspect,
            transfer,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        self.mark(|| crate::pass_timing::BETWEEN_PASSES.into());
        Ok(true)
    }
}

impl ResolveWriteback {
    /// A cropped copy retains the pitch of its parent. Several copies can
    /// also complete the entire image before the first guest read. Compare
    /// exact ranges in parent coordinates, including byte order and tiling.
    pub(super) fn owned_area(self, layout: Layout, ranges: &Ranges) -> Option<vk::Rect2D> {
        let row = layout.pitch.checked_mul(layout.texel_bytes)?;
        let tiled = self.info & (1 << 3) == 0;
        if !layout.base.is_multiple_of(WORD_BYTES)
            || !row.is_multiple_of(WORD_BYTES)
            || layout.texel_bytes != self.guest_bytes
            || (tiled && !layout.pitch.is_multiple_of(TILE))
            || ranges.is_empty()
        {
            return None;
        }
        let block = if tiled { layout.block_rows() } else { 1 };
        let rows = layout.height.checked_next_multiple_of(block)?;
        layout.base.checked_add(row.checked_mul(rows)?)?;
        let whole = vk::Rect2D::default().extent(vk::Extent2D {
            width: layout.pitch,
            height: layout.height,
        });
        let owns = |area: vk::Rect2D| {
            let (x, y) = (area.offset.x as u32, area.offset.y as u32);
            let vk::Extent2D { width, height } = area.extent;
            x <= layout.pitch
                && width <= layout.pitch - x
                && y <= layout.height
                && height <= layout.height - y
                && layout.copied_ranges([x, y], [width, height], tiled, self.info & 3) == *ranges
        };
        if self.area != whole && owns(self.area) {
            return Some(self.area);
        }
        owns(whole).then_some(whole)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u32 = 0x0500_4000;

    fn tiled(width: u32, height: u32, guest_bytes: u32) -> (ResolveWriteback, Layout, Ranges) {
        let layout = Layout {
            base: BASE,
            pitch: width,
            height,
            texel_bytes: guest_bytes,
        };
        let wb = ResolveWriteback {
            area: vk::Rect2D::default().extent(vk::Extent2D { width, height }),
            guest_bytes,
            info: 2,
        };
        let ranges = layout.copied_ranges([0, 0], [width, height], true, wb.info);
        (wb, layout, ranges)
    }

    #[test]
    fn complete_resolves_need_their_texels_but_not_tile_padding() {
        for (width, height, bytes) in [
            (1280, 720, 4),
            (1920, 1080, 4),
            (64, 17, 8),
            (32, 1, 8),
            (96, 65, 2),
            (96, 129, 1),
        ] {
            let (wb, layout, ranges) = tiled(width, height, bytes);
            let end = ranges.iter().last().unwrap().1;
            assert!(!ranges.covers((BASE, end)));
            assert_eq!(wb.owned_area(layout, &ranges), Some(wb.area));
            let interior = ranges.iter().nth(1).unwrap().0;
            for at in [BASE, interior, end - 1] {
                let mut missing = ranges.clone();
                missing.remove((at, at + 1));
                assert_eq!(wb.owned_area(layout, &missing), None);
            }
        }
    }

    #[test]
    fn a_single_dispatch_cannot_drop_an_earlier_band() {
        let (mut wb, layout, whole) = tiled(96, 44, 4);
        let full = wb.area;
        wb.area.extent.width = 80;
        let mut written = layout.copied_ranges([0, 0], [80, 44], true, wb.info);
        assert_eq!(wb.owned_area(layout, &written), Some(wb.area));
        written.union(layout.copied_ranges([95, 43], [1, 1], true, wb.info));
        assert_eq!(wb.owned_area(layout, &written), None);
        assert_eq!(wb.owned_area(layout, &whole), Some(full));
    }
}
