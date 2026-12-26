// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Pack a requested resolve directly into shared RAM. The regular writeback queue
//! keeps the pages protected through completion of the compute pass.

use super::writeback::ResolveWriteback;
use super::{PassEnd, VulkanRenderer};
use crate::buffer_compute::Region;
use crate::context::{layers, texel_bytes, Buffer};
use crate::resolve_memory::Ranges;
use crate::resolve_store::{Pass, ResolveStore};
use crate::xenos_formats::RESOLVE_SWAP_RED_BLUE;
use ash::vk;
use frey_gpu::tiling::{self, TILE};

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
    /// Only write whole owned surfaces. The staging path also handles
    /// individual bands and older copies still waiting for a CPU commit.
    pub(super) fn store_resolve(
        &mut self,
        address: u32,
        wb: ResolveWriteback,
    ) -> Result<bool, String> {
        if self.guest_stores.is_none() {
            return Ok(false);
        }
        let resolved = &self.resolved[&address];
        let Some(StoreSpan { end, tail }) = wb.store_span(address, &resolved.pending_readback)
        else {
            return Ok(false);
        };
        if self.staged_overlap(address, end) {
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
        let extent = vk::Extent2D {
            width: wb.width,
            height: wb.height,
        };
        let Some(target) = ram.and_then(|ram| Region::guest(ram, address, end)) else {
            return Ok(false);
        };
        let ram_buffer = target.buffer;
        let texels = u64::from(extent.width) * u64::from(extent.height);
        let source = stores.scratch(&self.context, texels * u64::from(image_bytes))?;
        let pass = Pass {
            source_word: 0,
            target_word: ((u64::from(address) - target.offset) / u64::from(WORD_BYTES)) as u32,
            x: 0,
            y: 0,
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
        stores.stores += 1;
        stores.bytes += texels * u64::from(wb.guest_bytes);

        self.mark(|| "resolve: store in guest RAM".to_string());
        self.end_pass(PassEnd::Resolve);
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
            // Reuse scratch after the last dispatch. The tail fill also
            // follows earlier transfers reading this part of guest RAM.
            barrier(
                (Stage::COMPUTE_SHADER | Stage::TRANSFER, Access::empty()),
                (Stage::TRANSFER, Access::TRANSFER_WRITE),
            );
            if let Some(range) = tail {
                // SAFETY: word-aligned, entirely inside the protected output.
                unsafe {
                    device.cmd_fill_buffer(
                        command,
                        ram_buffer,
                        range.start,
                        range.end - range.start,
                        0,
                    )
                };
            }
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
        Ok(true)
    }
}

struct StoreSpan {
    end: u32,
    tail: Option<std::ops::Range<u64>>,
}

impl ResolveWriteback {
    fn store_span(self, address: u32, ranges: &Ranges) -> Option<StoreSpan> {
        let row = self.width.checked_mul(self.guest_bytes)?;
        if address % WORD_BYTES != 0 || row % WORD_BYTES != 0 || row == 0 || self.height == 0 {
            return None;
        }
        let bytes = row.checked_mul(self.height)?;
        let mut end = address.checked_add(bytes)?;
        let mut tail = None;
        if self.info & (1 << 3) == 0 {
            if self.width % TILE != 0 {
                return None;
            }
            // Smaller texels interleave multiple tiles. Keep the CPU packer
            // unless every byte in those tiles is a texel.
            if self.guest_bytes < WORD_BYTES {
                if tiling::tiled_extent(self.width, self.height, self.guest_bytes) != bytes {
                    return None;
                }
            } else if self.height % TILE != 0 {
                let first = self.height / TILE * TILE;
                let start = address + first * row;
                end = address.checked_add(self.last_tile_end(first)?)?;
                tail = Some(u64::from(start)..u64::from(end));
            }
        }
        // A watch can extend to the page boundary beyond the last texel.
        ranges
            .covers((address, end))
            .then_some(StoreSpan { end, tail })
    }

    /// The CPU packer zeroes gaps up to the last texel. For word-sized and
    /// wider texels each tile occupies an independent block. Only the last
    /// partial tile can contain the highest byte, not necessarily at bottom right.
    fn last_tile_end(self, first: u32) -> Option<u32> {
        let last = (first..self.height)
            .flat_map(|y| {
                (self.width - TILE..self.width)
                    .map(move |x| tiling::tiled_offset(x, y, self.width, self.guest_bytes))
            })
            .max()?;
        (last + 1).checked_mul(self.guest_bytes)
    }
}
