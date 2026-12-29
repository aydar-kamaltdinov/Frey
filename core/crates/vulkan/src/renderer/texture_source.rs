// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Select the backing image for a texture fetch. A GPU resolve may cover all
//! or only part of the requested memory. Upload guest bytes only as a last resort.

use super::*;

impl VulkanRenderer {
    /// Choose a view for one fetch, from a resolve output or guest memory.
    pub(super) fn texture_uncached(
        &mut self,
        bus: &mut dyn GpuBus,
        words: [u32; 6],
    ) -> Result<(SampledView, TextureMemoKind), String> {
        let fetch = FetchConstant::decode(&words);
        let address = frey_gpu::bus::physical_address(fetch.base);
        let dimension = (words[5] >> 9) & 3;
        if dimension == TEXTURE_DIMENSION_2D
            && words[1] & TEXTURE_STACKED != 0
            && self.resolved.contains_key(&address)
        {
            return self
                .texture_stacked(address, &words, &fetch)
                .map(|view| (view, TextureMemoKind::Full { polled: false }));
        }
        // What the GPU returns for a constant never set is not documented; zero is our choice
        // and is reported. Fight Night Round 3 samples one weighted by a zero constant in the
        // pass that puts its menu on screen, so failing the draw left the screen black.
        if never_set(&words) && dimension != TEXTURE_DIMENSION_3D {
            self.ignored_note("texture fetch constant never set sampled as zero (undocumented)");
            let view = if dimension == TEXTURE_DIMENSION_CUBE && is_square_cube(&words) {
                SampledView::of(&self.blank_cube)
            } else {
                SampledView::of(&self.blank)
            };
            let blank = TextureMemoKind::Memory {
                polled: false,
                footprint: TextureFootprint::default(),
            };
            return Ok((view, blank));
        }
        if dimension == TEXTURE_DIMENSION_CUBE && is_square_cube(&words) {
            if let Some(view) = self.resolved_cube(address, fetch.width)? {
                return Ok((view, TextureMemoKind::Full { polled: false }));
            }
            if self.resolved.contains_key(&address) {
                self.ignored_note(
                    "cube texture over a resolve output not square-faced: blank cube",
                );
                return Ok((
                    SampledView::of(&self.blank_cube),
                    TextureMemoKind::Full { polled: false },
                ));
            }
        }
        self.resolve_overwritten(bus, address)?;
        if dimension == TEXTURE_DIMENSION_3D {
            return self.texture_volume(bus, address, &words, &fetch);
        }
        if let Some(depth) = self.sample_packed_depth(&words, &fetch, address)? {
            return Ok(depth);
        }
        if let TextureParts::Outputs(parts) = self.current_texture_parts(bus, &fetch, address)? {
            return self.sample_resolved_texture(address, &words, &fetch, &parts);
        }
        self.upload_guest_texture(bus, words, fetch, address, dimension)
    }

    /// Packed depth and stencil kept on the GPU, read through the fetch swizzle.
    ///
    /// `None` when this address is not a packed depth image at the resolve's version.
    /// A fetch smaller than the image samples its top-left rectangle.
    fn sample_packed_depth(
        &mut self,
        words: &[u32; 6],
        fetch: &FetchConstant,
        address: u32,
    ) -> Result<Option<(SampledView, TextureMemoKind)>, String> {
        let packed = fetch.format == FORMAT_8_8_8_8
            && self.resolved.get(&address).is_some_and(|r| {
                r.image.format == vk::Format::R32_SFLOAT
                    && self
                        .packed_depth
                        .get(&address)
                        .is_some_and(|p| p.version == r.version)
            });
        if !packed {
            return Ok(None);
        }
        self.packed_depth_uses.entry(address).or_default()[1] += 1;
        // `depth_color.frag` packs D24S8 `(D << 8) | S` in memory's unswapped component order
        // (`R = S[7:0], G = D[7:0], B = D[15:8], A = D[23:16]`), so `output_channels` maps a
        // ZYXW fetch to `(D[15:8], D[7:0], S[7:0], D[23:16])` and XYZW to `(S, D_lo, D_mid, D_hi)`.
        let channels = crate::xenos_formats::output_channels(
            (words[3] >> 1) & 0xFFF,
            self.packed_depth[&address].swapped,
        );
        let (full_width, full_height) = {
            let image = &self.packed_depth[&address].image;
            (image.width, image.height)
        };
        let view = if fetch.width < full_width || fetch.height < full_height {
            self.cropped_texture(
                address,
                &Self::top_left(address, fetch.height),
                fetch.width,
                fetch.height,
                true,
            )?
            .view
        } else {
            SampledView::of(&self.packed_depth[&address].image)
        };
        self.channel_view(view, channels)
            .map(|view| Some((view, TextureMemoKind::PackedDepth(address))))
    }

    /// Re-evaluate the parts after adopting tiled cells or discarding overwritten outputs.
    fn current_texture_parts(
        &mut self,
        bus: &mut dyn GpuBus,
        fetch: &FetchConstant,
        address: u32,
    ) -> Result<TextureParts, String> {
        let mut parts = self.texture_parts(fetch, address);
        if let TextureParts::Cells(cells) = &parts {
            if !self.adopt_cells(bus, fetch, address, cells)? {
                // The RAM upload reads each remaining owner in its own packing.
                return Ok(TextureParts::Memory);
            }
            parts = self.texture_parts(fetch, address);
        }
        if let TextureParts::Outputs(outputs) = &parts {
            let mut dropped = false;
            for part in outputs {
                let Source::Live(source) = part.source else {
                    continue;
                };
                if source != address {
                    // Check every source, even after the first invalidation.
                    dropped |= self.resolve_overwritten(bus, source)?;
                }
            }
            if dropped {
                return Ok(self.texture_parts(fetch, address));
            }
        }
        Ok(parts)
    }
}
