// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Pipeline selection, index buffers, and raster state for one draw.

use super::*;
use frey_gpu::registers::Registers;

/// The pipeline key a draw will look up, and the dynamic state recorded beside it.
struct RasterPipeline {
    key: PipelineKey,
    topology: vk::PrimitiveTopology,
    raster: crate::dynamic_state::Raster,
    blend_state: crate::dynamic_state::Blend,
    depth_clamp_draw: bool,
    eds3: crate::dynamic_state::Eds3Caps,
}

/// Colour targets a draw binds, and the mask nibbles that still write them.
struct DrawColorTargets {
    keys: [Option<TargetKey>; MAX_TARGETS],
    targets: u32,
    color_mask: u32,
}

/// How many colour targets a mask binds. RT0 is bound even when its nibble is 0;
/// targets 1-3 extend the count through the last nibble that writes.
fn enabled_color_targets(color_mask: u32) -> u32 {
    (1..MAX_TARGETS as u32)
        .rev()
        .find(|&target| (color_mask >> (4 * target)) & 0xF != 0)
        .map_or(1, |target| target + 1)
}

/// The nibbles of targets that were actually bound. `targets` is at most [`MAX_TARGETS`].
fn bound_color_mask(color_mask: u32, targets: u32) -> u32 {
    color_mask & ((1u32 << (4 * targets)) - 1)
}

/// Colour attachment `place` on the sample layout the pass already resolved. A 4x surface
/// aliased as 1x is wider; every attachment uses that width, so a narrow MRT keeps the full
/// pass (Forza's screen-wide lighting mask clear).
fn color_attachment(place: TargetKey, layout: TargetKey) -> TargetKey {
    TargetKey {
        base: place.base,
        format: place.format,
        pitch: layout.pitch,
        samples: layout.samples,
        msaa: layout.msaa,
    }
}

/// Attachments up to the first key that repeats an earlier one. The same image as two
/// attachments of a pass is undefined; Beyond Good & Evil HD's clear enables all four
/// masks with every RB_COLOR_INFO 0.
fn take_unique_targets(found: &[TargetKey]) -> ([Option<TargetKey>; MAX_TARGETS], u32) {
    let mut keys = [None; MAX_TARGETS];
    let mut count = 0usize;
    for &key in found.iter().take(MAX_TARGETS) {
        if keys[..count].contains(&Some(key)) {
            break;
        }
        keys[count] = Some(key);
        count += 1;
    }
    (keys, count as u32)
}

impl VulkanRenderer {
    /// Notes (in the report) a draw whose first vertices' float positions are not finite or
    /// beyond 1e6 in magnitude
    pub(super) fn check_positions(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        positions: PositionStream,
    ) -> Result<(), String> {
        let PositionStream {
            constant,
            stride,
            offset,
            format,
            vertices,
        } = positions;
        const CHECKED_VERTICES: u32 = 64;
        const FAR: f32 = 1.0e6;
        let components = match format {
            shader::format::K_32_FLOAT => 1,
            shader::format::K_32_32_FLOAT => 2,
            shader::format::K_32_32_32_FLOAT => 3,
            shader::format::K_32_32_32_32_FLOAT => 4,
            _ => return Ok(()),
        };
        let count = vertices.min(CHECKED_VERTICES);
        let stride = stride.max(offset + components);
        let words = Self::vertex_words(bus, constant, count * stride, false)?;
        for vertex in 0..count {
            let at = (vertex * stride + offset) as usize;
            let Some(values) = words.get(at..at + components as usize) else {
                break;
            };
            let floats: Vec<f32> = values.iter().map(|&w| f32::from_bits(w)).collect();
            if floats.iter().any(|v| !v.is_finite() || v.abs() > FAR) {
                let note = format!(
                    "suspicious vertex positions: vs {:08x} format {format} stride {stride} vertex {vertex} {floats:?}",
                    draw.vertex_hash >> 32
                );
                self.ignored_note(&note);
                // Debugging (env FREY_LOG_SUSPICIOUS_VERTICES=1): where the buffer is and the
                // words of the vertices around the first bad one (stderr)
                if env_once!("FREY_LOG_SUSPICIOUS_VERTICES").is_some() {
                    let base = reg::FETCH_CONSTANTS + 2 * constant;
                    let (first, second) =
                        (bus.registers().get(base), bus.registers().get(base + 1));
                    eprintln!(
                        "{note}: buffer {:08X}, {} words, fetch words {first:08X} {second:08X}",
                        first & !3,
                        (second >> 2) & 0xFF_FFFF
                    );
                    for near in vertex.saturating_sub(2)..(vertex + 3).min(count) {
                        let at = (near * stride) as usize;
                        let row: Vec<String> = words
                            .get(at..at + stride as usize)
                            .unwrap_or(&[])
                            .iter()
                            .map(|w| format!("{w:08X}"))
                            .collect();
                        eprintln!("  vertex {near}: {}", row.join(" "));
                    }
                }
                break;
            }
        }
        Ok(())
    }
    /// The depth offset of polygon offset (PA_SU_SC_MODE_CNTL POLY_OFFSET_FRONT/BACK_ENABLE,
    /// PA_SU_POLY_OFFSET_FRONT/BACK_OFFSET, a2xx rnndb; the title sets it, e.g. 0.0001 on Fable
    /// II's occlusion boxes and points).
    /// Returns `(constant_depth_offset, slope_scale)`. The constant offset is in D3D9 depth
    /// units (added in the vertex shader), while `PA_SU_POLY_OFFSET_*_SCALE` is stored in 1/16
    /// subpixel units (16x D3D9 `SLOPESCALEDEPTHBIAS`) and divided by 16 before being passed
    /// to Vulkan's dynamic `vkCmdSetDepthBias` (`depthBiasSlopeFactor`).
    pub(super) fn polygon_offset(&mut self, bus: &mut dyn GpuBus) -> (f32, f32) {
        let r = bus.registers();
        let mode = r.get(reg::PA_SU_SC_MODE_CNTL);
        let (front, back) = (
            mode & POLY_OFFSET_FRONT_ENABLE != 0,
            mode & POLY_OFFSET_BACK_ENABLE != 0,
        );
        let (scale, offset) = match (front, back) {
            (true, _) => (
                r.get(reg::PA_SU_POLY_OFFSET_FRONT_SCALE),
                r.get(reg::PA_SU_POLY_OFFSET_FRONT_OFFSET),
            ),
            (false, true) => (
                r.get(reg::PA_SU_POLY_OFFSET_BACK_SCALE),
                r.get(reg::PA_SU_POLY_OFFSET_BACK_OFFSET),
            ),
            (false, false) => return (0.0, 0.0),
        };
        let back_differs = front
            && back
            && (
                r.get(reg::PA_SU_POLY_OFFSET_BACK_OFFSET),
                r.get(reg::PA_SU_POLY_OFFSET_BACK_SCALE),
            ) != (offset, scale);
        if back_differs {
            self.ignored_note("polygon offset: back faces take the front offset");
        }
        // Debugging (env FREY_POLY_OFFSET_SCALE=<x>): offsets x times larger (units test)
        static FACTOR: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let factor = *FACTOR.get_or_init(|| {
            std::env::var("FREY_POLY_OFFSET_SCALE")
                .ok()
                .and_then(|t| t.parse().ok())
                .unwrap_or(1.0)
        });
        (
            f32::from_bits(offset) * factor,
            (f32::from_bits(scale) / 16.0) * factor,
        )
    }
    /// The vertex indices of a draw as a triangle/line/point list for Vulkan.
    /// The draw's vertex indices into `source` (`words`: scratch), both reused from draw to
    /// draw so no index list is allocated; the topology to draw them with.
    /// Writes the final index list and returns its topology and largest emitted index
    /// (`crate::geometry::indices`).
    pub(super) fn indices(
        bus: &mut dyn GpuBus,
        draw: &Draw,
        words: &mut Vec<u32>,
        source: &mut Vec<u32>,
    ) -> Result<(vk::PrimitiveTopology, Option<u32>), String> {
        let d = debug();
        crate::geometry::indices(
            bus,
            draw,
            words,
            source,
            crate::geometry::IndexDebug {
                log_draw_state: d.log_draw_state,
                log_patches: d.log_patches.as_deref(),
                patch: d.patch,
                log_unknown_primitives: d.log_unknown_primitives,
            },
        )
    }
    /// The draw's index list ready for drawing (`PreparedList`): its topology, the highest and
    /// the lowest vertex index, and its range in the index cache when it is kept there. Otherwise the list is in
    /// `source` (`indices`). Index buffers in guest memory are kept
    /// (`index_cache`) unless the draw changes its vertices (rectangles, patches), exports
    /// memory or is being dumped.
    pub(super) fn prepared_indices(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        exporting: bool,
        tessellated: bool,
        words: &mut Vec<u32>,
        source: &mut Vec<u32>,
    ) -> Result<PreparedList, String> {
        use primitive::*;
        // Auto indices (0..count, no buffer) are kept too: their list depends on the count,
        // primitive, offset and restart index only (never rewritten). Made and copied for
        // every such draw, they were part of the 40 % of Fable II's draws that missed the cache
        let auto = draw.source_select() == SOURCE_AUTO;
        let kept = (draw.source_select() == SOURCE_DMA
            || (auto && AUTO_INDEX_LISTS.with(|on| *on)))
            && draw.count() > 0
            && !exporting
            && draw.primitive() != RECTANGLE_LIST
            && (draw.primitive() != QUAD_PATCH
                || (debug().patch.is_none() && debug().log_patches.is_none()))
            && debug().dump_draw.is_none()
            && !debug().log_draw_state;
        // A quad patch list is a grid per patch, shaped by the tessellation mode and levels:
        // kept under them (each list was made again for every draw, 1.3-1.6 ms of Fable II's
        // GPU thread a frame for 700 small patch draws)
        let tessellation = if draw.primitive() == QUAD_PATCH {
            let r = bus.registers();
            [
                r.get(reg::VGT_HOS_CNTL) & TESS_MODE_MASK,
                r.get(reg::VGT_HOS_MIN_TESS_LEVEL),
                r.get(reg::VGT_HOS_MAX_TESS_LEVEL),
            ]
        } else {
            [0; 3]
        };
        if tessellated || (kept && draw.primitive() == QUAD_PATCH) {
            return self.prepared_patch_list(bus, draw, words, source, tessellation, tessellated);
        }
        if !kept {
            self.index_lists_unkept[(draw.source_select() & 3) as usize] += 1;
            let (topology, maximum) = Self::indices(bus, draw, words, source)?;
            return Ok(PreparedList::unkept(topology, maximum, source));
        }
        let registers = bus.registers();
        let restart = registers.get(reg::PA_SU_SC_MODE_CNTL) & MULTI_PRIM_IB_ENABLE != 0
            && matches!(draw.primitive(), TRIANGLE_STRIP | TRIANGLE_FAN | LINE_STRIP);
        let index_key = |base, wide, swap| index_cache::Key {
            base,
            count: draw.count(),
            state: index_cache::Key::state(wide, swap, draw.primitive()),
            offset: registers.get(reg::VGT_INDX_OFFSET),
            reset: restart.then(|| registers.get(reg::VGT_MULTI_PRIM_IB_RESET_INDEX)),
            tessellation,
            grid: 0,
        };
        if auto {
            // No guest address is u32::MAX. An auto list cannot alias a buffer.
            let key = index_key(u32::MAX, false, 0);
            if let Some(entry) = self.index_cache.lookup(key, 0, self.submissions) {
                source.clear();
                self.auto_lists_reused += 1;
                return Ok(PreparedList::kept(entry));
            }
            let (topology, maximum) = Self::indices(bus, draw, words, source)?;
            let range = self.keep_index_list(key, 0, None, topology, maximum, source);
            return Ok(PreparedList::new(topology, maximum, source, range));
        }
        // The bytes `indices` reads: whole words from the word boundary
        let size = if draw.index_32() { 4 } else { 2 };
        let base = draw.payload.first().copied().unwrap_or(0) & !(size - 1);
        let swap = draw.payload.get(1).copied().unwrap_or(0) >> 30;
        let (start, bytes) = (
            base & !3,
            ((base & 3) + draw.count() * size).next_multiple_of(4),
        );
        let key = index_key(base, draw.index_32(), swap);
        // A checked epoch can reuse the list without querying the byte range.
        let epoch = bus.gpu_epoch();
        let check_epoch = epoch.is_some_and(|_| INDEX_EPOCH_CHECK.with(|on| *on));
        let version = match self.index_cache.find(
            key,
            start,
            bytes,
            self.frames,
            epoch,
            check_epoch,
            self.submissions,
            || bus.range_version(start, bytes),
        ) {
            index_cache::Found::Hit(entry) => {
                source.clear();
                return Ok(PreparedList::kept(entry));
            }
            index_cache::Found::Unkept => {
                let (topology, maximum) = Self::indices(bus, draw, words, source)?;
                return Ok(PreparedList::unkept(topology, maximum, source));
            }
            index_cache::Found::Miss(version) => version,
        };
        if self
            .index_cache
            .observe_before_watch(start, bytes, self.frames, |page| {
                bus.range_version(page << 12, 4096)
            })
        {
            let (topology, maximum) = Self::indices(bus, draw, words, source)?;
            return Ok(PreparedList::unkept(topology, maximum, source));
        }
        // The version, then the watch, then the read (`version_then_watch`)
        let version = bus.range_version(start, bytes).unwrap_or(version);
        let began = crate::frame_costs::now_nanos();
        bus.watch_as(frey_gpu::bus::Watched::Indices, start, bytes);
        WATCH_NANOS[0].fetch_add(
            crate::frame_costs::now_nanos().saturating_sub(began),
            std::sync::atomic::Ordering::Relaxed,
        );
        let (topology, maximum) = Self::indices(bus, draw, words, source)?;
        let range = self.keep_index_list(key, version, epoch, topology, maximum, source);
        Ok(PreparedList::new(topology, maximum, source, range))
    }
    /// A quad patch draw's list from guest memory, kept by its grid: the list depends only on
    /// each patch's number and segments (`geometry::patch_cells`), so the few raw values are
    /// read for every draw and the grid is made only for a new shape. Fable II's adaptive
    /// terrain factors come from memory exports written every frame, yet round to the same
    /// segments: made for every draw, their grids were ~1 ms of the GPU thread a frame
    pub(super) fn prepared_patch_list(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        words: &mut Vec<u32>,
        source: &mut Vec<u32>,
        tessellation: [u32; 3],
        tessellated: bool,
    ) -> Result<PreparedList, String> {
        crate::geometry::read_indices(bus, draw, words, source)?;
        let offset = bus.registers().get(reg::VGT_INDX_OFFSET);
        // Adaptive draws' values are edge factors: no offset (`geometry::indices`)
        if tessellation[0] != TESS_MODE_ADAPTIVE && offset != 0 {
            for index in source.iter_mut() {
                *index = index.wrapping_add(offset);
            }
        }
        let template = match source.as_slice() {
            &[patch] if !tessellated && tessellation[0] != TESS_MODE_ADAPTIVE => {
                let level = f32::from_bits(bus.registers().get(reg::VGT_HOS_MAX_TESS_LEVEL));
                let segments = crate::geometry::patch_segments(level);
                crate::geometry::patch_grid_vertex_offset(patch, segments)
                    .map(|(offset, maximum)| (patch, segments, offset, maximum))
            }
            _ => None,
        };
        if let Some((patch, segments, vertex_offset, maximum)) = template {
            let range = self.index_cache.quad_grid_template(
                segments,
                vertex_offset,
                self.submissions,
                self.retired,
                |offset| {
                    let mapped = self.index_cache_buffer.mapped.expect("mapped");
                    // SAFETY: the allocation has three words per square. Each write is
                    // six halfwords, at a word-aligned offset and outside all live allocations.
                    unsafe {
                        let out = mapped.cast::<u32>().add(offset as usize).cast::<[u16; 6]>();
                        for (position, cell) in
                            crate::geometry::quad_grid_template(segments).enumerate()
                        {
                            out.add(position).write(cell);
                        }
                    }
                },
            );
            if range.is_some() {
                source.clear();
            } else {
                crate::geometry::patch_grid(&[(patch, segments)], true, source);
            }
            let topology = vk::PrimitiveTopology::TRIANGLE_LIST;
            return Ok(PreparedList::new(topology, Some(maximum), source, range));
        }
        let cells = crate::geometry::patch_cells(bus, source);
        // FNV-1a over the cells
        let grid = cells
            .iter()
            .fold(0xCBF2_9CE4_8422_2325u64, |hash, &(p, segments)| {
                let hash = (hash ^ u64::from(p)).wrapping_mul(0x0100_0000_01B3);
                (hash ^ u64::from(segments)).wrapping_mul(0x0100_0000_01B3)
            });
        let key = index_cache::Key {
            base: u32::MAX,
            count: draw.count(),
            // Hardware tessellated lists (one cell a patch) apart from grids
            state: index_cache::Key::state(false, 0, primitive::QUAD_PATCH)
                | (tessellated as u32) << 31,
            offset: 0,
            reset: None,
            tessellation,
            grid,
        };
        if let Some(entry) = self.index_cache.lookup(key, 0, self.submissions) {
            source.clear();
            return Ok(PreparedList::kept(entry));
        }
        // Tessellated: a cell a patch for the tessellator (`crate::tessellation`); else the
        // grid's triangles
        let topology = if tessellated {
            source.clear();
            source.extend(
                cells
                    .iter()
                    .map(|&(patch, segments)| crate::tessellation::cell(patch, segments)),
            );
            vk::PrimitiveTopology::PATCH_LIST
        } else {
            crate::geometry::patch_grid(&cells, true, source);
            vk::PrimitiveTopology::TRIANGLE_LIST
        };
        let maximum = source.iter().copied().max();
        let range = self.keep_index_list(key, 0, None, topology, maximum, source);
        Ok(PreparedList::new(topology, maximum, source, range))
    }
    /// `source` copied into the index cache under `key` at `version`: its range, or
    /// None (empty, or no room)
    pub(super) fn keep_index_list(
        &mut self,
        key: index_cache::Key,
        version: u32,
        checked: Option<u64>,
        topology: vk::PrimitiveTopology,
        maximum: Option<u32>,
        source: &[u32],
    ) -> Option<index_cache::Range> {
        if source.is_empty() {
            return None;
        }
        let words = source.len() as u32;
        let offset = self.index_cache.place(key, words, self.retired)?;
        // SAFETY: the place lies inside the mapped cache buffer; no submission reads it (new
        // places only)
        let out = unsafe {
            std::slice::from_raw_parts_mut(
                self.index_cache_buffer
                    .mapped
                    .expect("mapped")
                    .cast::<u32>()
                    .add(offset as usize),
                words as usize,
            )
        };
        out.copy_from_slice(source);
        let data = index_cache::Prepared {
            topology,
            maximum,
            minimum: lowest_index(source),
            checked,
            packed_count: None,
        };
        let last_used = self.submissions;
        self.index_cache.insert(
            key,
            vertex_cache::Entry {
                offset,
                words,
                version,
                last_used,
                data,
            },
        );
        Some(data.range(offset, words))
    }
    /// Rectangle list expansion (`crate::geometry::expand_rectangles`).
    pub(super) fn expand_rectangles(
        indices: &[u32],
        data: &mut [Vec<u32>],
        strides: &[u32],
        position: Option<(usize, u32)>,
        position_format: u32,
        position_signed: bool,
    ) -> Result<Vec<u32>, String> {
        crate::geometry::expand_rectangles(
            indices,
            data,
            strides,
            position,
            position_format,
            position_signed,
        )
    }
    pub(super) fn draw_scissor(
        r: &frey_gpu::registers::Registers,
        pitch: u32,
        scale: u32,
    ) -> vk::Rect2D {
        let (tl, br) = (
            r.get(reg::PA_SC_WINDOW_SCISSOR_TL),
            r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
        );
        // The window scissor moves with the window offset unless TL bit 31 disables it
        let (wx, wy) = if tl & SCISSOR_WINDOW_OFFSET_DISABLE == 0 {
            window_offset(r.get(reg::PA_SC_WINDOW_OFFSET))
        } else {
            (0, 0)
        };
        let shift = |v: u32, by: i32| (v as i32 + by).max(0) as u32;
        let (mut x0, mut y0) = (
            shift(tl & 0x7FFF, wx) * scale,
            shift((tl >> 16) & 0x7FFF, wy) * scale,
        );
        let (mut x1, mut y1) = (
            shift(br & 0x7FFF, wx) * scale,
            shift((br >> 16) & 0x7FFF, wy) * scale,
        );
        // Xenos always intersects window scissor with screen scissor (in EDRAM coordinates,
        // without PA_SC_WINDOW_OFFSET). D3D9 often leaves PA_SC_WINDOW_SCISSOR_BR wide open
        // (0x7FFF -> TARGET_HEIGHT = 2048) while setting PA_SC_SCREEN_SCISSOR_BR to the real
        // render target dimensions.
        let (screen_tl, screen_br) = (
            r.get(reg::PA_SC_SCREEN_SCISSOR_TL),
            r.get(reg::PA_SC_SCREEN_SCISSOR_BR),
        );
        if screen_br != 0 {
            x0 = x0.max((screen_tl & 0x7FFF) * scale);
            y0 = y0.max(((screen_tl >> 16) & 0x7FFF) * scale);
            x1 = x1.min((screen_br & 0x7FFF) * scale);
            y1 = y1.min(((screen_br >> 16) & 0x7FFF) * scale);
        }
        let (x1, y1) = (x1.min(pitch), y1.min(TARGET_HEIGHT));
        vk::Rect2D {
            offset: vk::Offset2D {
                x: x0 as i32,
                y: y0 as i32,
            },
            extent: vk::Extent2D {
                width: x1.saturating_sub(x0),
                height: y1.saturating_sub(y0),
            },
        }
    }
    /// A texture dump (`FREY_DUMP_TEXTURES`) written now: kept until the renderer was dropped,
    /// none were written when a run ended by its time limit
    pub(super) fn write_dump((path, texels): (String, Vec<u8>)) {
        if let Some(directory) = std::path::Path::new(&path).parent() {
            let _ = std::fs::create_dir_all(directory);
        }
        let _ = std::fs::write(&path, texels);
    }

    /// The colour targets this draw binds. A depth-only draw borrows the open pass's targets.
    /// A colour draw binds the targets `RB_COLOR_MASK` names, on the surface's layout.
    fn draw_color_targets(
        &mut self,
        bus: &mut dyn GpuBus,
        target_key: TargetKey,
    ) -> Result<DrawColorTargets, String> {
        if self.depth_only {
            Ok(self.borrowed_color_targets(bus, target_key))
        } else {
            self.masked_color_targets(bus, target_key)
        }
    }

    /// Colour targets a depth-only draw borrows from the open pass on its depth image.
    /// The pipeline keeps that pass's formats and attachment count, and the colour mask
    /// stays clear (VUID-vkCmdDraw-colorAttachmentCount-06179,
    /// dynamicRenderingUnusedAttachments-08910). Those formats stay the pass's own: Turnip
    /// treats a pipeline whose colour formats are all undefined as a pipeline without colour
    /// attachments, and that dropped the colour of Fable II's 2x MSAA scene pass. With no
    /// such pass the draw opens depth alone and has no colour attachments.
    fn borrowed_color_targets(
        &mut self,
        bus: &mut dyn GpuBus,
        surface: TargetKey,
    ) -> DrawColorTargets {
        let depth_base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
        let depth_key = (
            depth_base,
            surface.pitch,
            surface.samples.max(1),
            surface.msaa,
        );
        let open = self
            .pass
            .filter(|&open| self.open_pass_is(open, depth_key))
            .map(|(open, _)| open);
        self.passes_kept_for_fewer_targets += open.is_some() as u64;
        let (keys, targets) = depth_only_targets(open);
        DrawColorTargets {
            keys,
            targets,
            color_mask: 0,
        }
    }

    /// Colour targets `RB_COLOR_MASK` names. Each keeps its own EDRAM place and format and
    /// takes `surface`'s layout. A repeated key ends the list, and the mask keeps the
    /// nibbles of the targets that were bound.
    fn masked_color_targets(
        &mut self,
        bus: &mut dyn GpuBus,
        surface: TargetKey,
    ) -> Result<DrawColorTargets, String> {
        let color_mask = bus.registers().get(reg::RB_COLOR_MASK) & 0xFFFF;
        let wanted = enabled_color_targets(color_mask);
        let mut found = [surface; MAX_TARGETS];
        let mut kept = 0usize;
        for index in 0..wanted as usize {
            found[kept] = color_attachment(self.color_target_at(bus, index)?, surface);
            // A repeated key leaves the unique count where it was: the list ends here.
            if take_unique_targets(&found[..=kept]).1 as usize == kept {
                break;
            }
            kept += 1;
        }
        let (keys, targets) = take_unique_targets(&found[..kept]);
        Ok(DrawColorTargets {
            keys,
            targets,
            color_mask: bound_color_mask(color_mask, targets),
        })
    }

    fn can_cull_triangles(&self, draw: &Draw, tessellated: bool) -> bool {
        !tessellated
            && matches!(
                draw.primitive(),
                primitive::TRIANGLE_LIST | primitive::TRIANGLE_STRIP | primitive::TRIANGLE_FAN
            )
            && interpreter_mode() == InterpreterMode::Off
            && self.extents.is_none()
            && self.renderdoc.is_none()
            && !self.logging_samples()
            && debug().dump_after_draw.is_none()
            && env_once!("FREY_SPIRV_REPLACE").is_none()
            && env_once!("FREY_VS_TRACE").is_none()
            && env_once!("FREY_PS_TRACE").is_none()
    }

    /// Even a fully clipped draw can change the pass or start a query.
    fn cull_blockers(
        &self,
        r: &Registers,
        inputs: &DrawKeyInputs,
        keys: &[Option<TargetKey>; MAX_TARGETS],
        scissor: vk::Rect2D,
    ) -> EarlyCullBlock {
        let DrawControl {
            target_key,
            sample_scale,
            ..
        } = inputs.control;
        let tessellated = inputs.tessellated;
        let depth_base = r.get(reg::RB_DEPTH_INFO) & 0xFFF;
        let depth_key = (
            depth_base,
            target_key.pitch,
            target_key.samples.max(1),
            target_key.msaa,
        );
        let write_mask = r.get(reg::RB_COLOR_MASK);
        let color_encoding = !self.depth_only
            && keys.iter().enumerate().any(|(i, target)| {
                let Some(target) = target else { return false };
                let bit = 1 << i;
                let float10 = self.control.float10_targets & bit != 0;
                let writes = (write_mask >> (4 * i)) & 0xF != 0;
                writes
                    && (float10 || self.control.unorm_targets & bit != 0)
                    && self
                        .targets
                        .get(target)
                        .is_none_or(|entry| entry.has_float10 != float10)
            });
        EarlyCullBlock {
            clears: has_pending_attachment_clear(
                keys,
                depth_key,
                self.pass_height,
                &self.pending_clears,
                &self.pending_depth_clears,
            ),
            pass: !self.open_pass_is((*keys, depth_base), depth_key)
                || (self.pass_tessellated != tessellated && env_once!("FREY_TESS_PASS").is_some()),
            height: scissor.offset.y as u32 + scissor.extent.height > self.pass_height,
            query: self.counting_samples && self.slot.open_query_scale != Some(sample_scale),
            color_encoding,
        }
    }

    fn note_raster_state(&mut self, registers: &Registers, control: &DrawControl) {
        let DrawControl {
            clip_cntl,
            alpha_to_coverage,
            target_key,
            ..
        } = *control;
        if clip_cntl & 0x3F != 0 {
            self.ignored_note("reg::PA_CL_CLIP_CNTL user clip planes enabled (ignored)");
        }
        if clip_cntl & ((1 << 26) | (1 << 27)) != 0 {
            self.ignored_note("reg::PA_CL_CLIP_CNTL ZCLIP_NEAR/FAR_DISABLE (ignored)");
        }
        if clip_cntl & CLIP_DISABLE == 0 && clip_cntl & (1 << 19) == 0 {
            self.ignored_note(
                "reg::PA_CL_CLIP_CNTL OpenGL [-1,1] clip space (DX_CLIP_SPACE_DEF=0)",
            );
        }
        let vs_const_base = registers.get(reg::SQ_VS_CONST) & 0x1FF;
        let ps_const_base = registers.get(reg::SQ_PS_CONST) & 0x1FF;
        if vs_const_base != 0 || (ps_const_base != 0 && ps_const_base != shader::STAGE_CONSTANTS) {
            self.ignored_note(
                "reg::SQ_VS_CONST / reg::SQ_PS_CONST non-default constant window base",
            );
        }
        if alpha_to_coverage && target_key.samples == 1 {
            self.ignored_note("reg::RB_COLORCONTROL ALPHA_TO_MASK_ENABLE on 1x MSAA fallback");
        }
    }

    /// The pipeline key, with culling, depth, blend, and topology left in the dynamic state
    /// when the device sets those at the draw.
    fn raster_pipeline(
        &self,
        registers: &Registers,
        draw: &Draw,
        inputs: &DrawKeyInputs,
        colors: &DrawColorTargets,
        rectangles: bool,
    ) -> RasterPipeline {
        let DrawControl {
            target_key,
            color_control,
            clip_disabled,
            alpha_to_coverage,
            ..
        } = inputs.control;
        let DrawColorTargets {
            keys,
            targets,
            color_mask,
        } = *colors;
        let topology = if rectangles {
            vk::PrimitiveTopology::TRIANGLE_LIST
        } else {
            inputs.topology
        };
        let blend = if color_control & (1 << 5) != 0 {
            [0; MAX_TARGETS]
        } else {
            std::array::from_fn(|target| {
                let mask = (color_mask >> (4 * target)) & 0xF;
                blend_control_for_mask(registers.get(reg::BLEND_REGISTERS[target]), mask)
            })
        };
        let formats = pipeline_attachment_formats(keys);
        let mut key = PipelineKey {
            formats,
            clip_disabled,
            samples: target_key.samples.max(1),
            vertex: inputs.vertex,
            pixel: inputs.pixel,
            blend,
            targets,
            color_mask,
            alpha_to_coverage,
            // Rectangles have no facing to cull
            cull: if rectangles {
                0
            } else {
                registers.get(reg::PA_SU_SC_MODE_CNTL) & 0x7
            },
            topology: topology.as_raw(),
            depth: registers.get(reg::RB_DEPTHCONTROL)
                & (DEPTH_ENABLE | DEPTH_WRITE | 0x70 | STENCIL_FIELDS),
        };
        // Debugging (env FREY_DEBUG_RASTER): "nocull" draws both faces, "always" passes
        // every depth test
        // FREY_DEBUG_RASTER_VS=<hash prefix>[,<prefix>...]: only those vertex shaders' draws
        if let Some(debug) = debug().raster.as_ref().filter(|_| {
            env_once!("FREY_DEBUG_RASTER_VS").is_none_or(|prefixes| {
                let hash = format!("{:016x}", draw.vertex_hash);
                prefixes.split(',').any(|prefix| hash.starts_with(prefix))
            })
        }) {
            if debug.contains("nocull") {
                key.cull &= !3;
            }
            // "always" for every draw, "always4" / "always5" for colour / depth-only ones
            let always = if debug.contains("always4") {
                !self.depth_only
            } else if debug.contains("always5") {
                self.depth_only
            } else {
                debug.contains("always")
            };
            if always {
                key.depth = (key.depth & !0x70) | (7 << 4);
            }
        }
        // Debugging: a shown register (FREY_PS_SHOW) is written as it is, not blended
        static SHOW_HASH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let show_hash = SHOW_HASH.get_or_init(|| std::env::var("FREY_PS_SHOW_HASH").ok());
        if show_hash
            .as_ref()
            .is_some_and(|prefix| format!("{:016x}", draw.pixel_hash).starts_with(prefix.as_str()))
        {
            key.blend = [0; MAX_TARGETS];
        }
        // Culling, depth, stencil and the exact topology are set at the draw (`dynamic_state`):
        // the pipelines leave them out of their key
        let raster = crate::dynamic_state::Raster {
            cull: key.cull,
            depth: key.depth,
            topology: topology.as_raw(),
        };
        // Slots past the targets (unused attachments) neither blend nor write: masks 0
        let own = key.targets as usize;
        let blend_state = crate::dynamic_state::Blend {
            blend: std::array::from_fn(|target| if target < own { key.blend[target] } else { 0 }),
            color_mask: key.color_mask & (((1u64 << (4 * own)) - 1) as u32),
            targets: self.context.device.eds3.color_slots(key.targets) as u32,
        };
        let depth_clamp_draw = key.clip_disabled && self.context.device.depth_clamp;
        let eds3 = self.context.device.eds3;
        let (key, topology) = if crate::dynamic_state::enabled() {
            let class = crate::dynamic_state::topology_class(topology);
            let mut key = PipelineKey {
                cull: 0,
                depth: 0,
                topology: class.as_raw(),
                ..key
            };
            if eds3.blend {
                key.blend = [0; MAX_TARGETS];
                key.color_mask = 0;
            }
            if eds3.alpha_to_coverage {
                key.alpha_to_coverage = false;
            }
            if eds3.depth_clamp {
                key.clip_disabled = false;
            }
            (key, class)
        } else {
            (key, topology)
        };
        RasterPipeline {
            key,
            topology,
            raster,
            blend_state,
            depth_clamp_draw,
            eds3,
        }
    }

    /// Colour targets, pipeline key, scissor, and the draws that never reach the recorder.
    ///
    /// `None` skips the draw: it has no indices, its scissor is empty and nothing else needs
    /// the pass, or every triangle is outside the scissor and the pass is already in the
    /// state this draw would have left.
    pub(super) fn prepare_draw_raster(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        indices: &[u32],
        cached_indices: Option<index_cache::Range>,
        inputs: DrawKeyInputs,
    ) -> Result<Option<DrawRasterPlan>, String> {
        let DrawControl {
            target_key, scale, ..
        } = inputs.control;
        if indices.is_empty() && cached_indices.is_none() {
            self.ignored_note(&format!(
                "draw without indices skipped (primitive {})",
                draw.primitive()
            ));
            return Ok(None);
        }
        let colors = self.draw_color_targets(bus, target_key)?;
        let DrawColorTargets {
            keys,
            targets,
            color_mask,
        } = colors;
        // Debugging (env FREY_LOG_FRAME_DRAWS=<frame>): the images each draw of that frame
        // goes into (after `edram_alias`)
        if debug().frame_draws == Some(self.frames) {
            let images: Vec<String> = keys
                .iter()
                .take(targets as usize)
                .flatten()
                .map(|key| {
                    let size = self
                        .targets
                        .get(key)
                        .map(|t| (t.image.width, t.image.height, t.drawn_height));
                    format!(
                        "{:03X}/{}/{}x{} {size:?}",
                        key.base, key.pitch, key.format, key.samples
                    )
                })
                .collect();
            eprintln!("frame draw targets: scale {scale} mask {color_mask:04X} {images:?}");
        }
        let registers = bus.registers();
        self.note_raster_state(registers, &inputs.control);
        let scissor = Self::draw_scissor(registers, target_key.pitch, scale);
        let empty_scissor = scissor.extent.width == 0 || scissor.extent.height == 0;
        let log_pixel_key = env_once!("FREY_LOG_PIXEL_KEY");
        let log_draw_index = env_once!("FREY_LOG_DRAW_INDEX");
        // No raster work can reach the recorder with this scissor. Shader checks, export
        // synchronization and colour/depth alias bookkeeping have already run.
        let can_skip = !inputs.exporting
            && self.log_left == 0
            && log_pixel_key.is_none()
            && log_draw_index.is_none()
            && self.texture_dump.is_none()
            && !debug().log_dropped_draws
            && debug().dump_draw.is_none()
            && debug().skip_texture.is_none();
        if empty_scissor && can_skip {
            self.note_empty_scissor(bus.registers(), draw, inputs.exporting);
            return Ok(None);
        }

        let projection = DrawViewport::from_registers(registers, &inputs.control);
        let position_cull_late = if can_skip
            && projection.vport_snap[0] != 0.0
            && self.can_cull_triangles(draw, inputs.tessellated)
            && self.position_bounds.misses(
                bus,
                draw,
                projection.viewport,
                projection.vport_snap,
                projection.transform[0],
                scissor,
            ) {
            let blocked = self.cull_blockers(bus.registers(), &inputs, &keys, scissor);
            if !blocked.blocks() {
                self.position_culled[0][0] += 1;
                self.position_culled[0][1] += u64::from(draw.count());
                return Ok(None);
            }
            Some(blocked)
        } else {
            None
        };

        // geometry::indices marks rectangle lists with the patch topology.
        let rectangles =
            inputs.topology == vk::PrimitiveTopology::PATCH_LIST && !inputs.tessellated;
        let RasterPipeline {
            key,
            topology,
            raster,
            blend_state,
            depth_clamp_draw,
            eds3,
        } = self.raster_pipeline(bus.registers(), draw, &inputs, &colors, rectangles);
        Ok(Some(DrawRasterPlan {
            projection,
            rectangles,
            topology,
            key,
            raster,
            blend_state,
            depth_clamp_draw,
            eds3,
            scissor,
            empty_scissor,
            position_cull_late,
            keys,
            color_mask,
            log_pixel_key,
            log_draw_index,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::{bound_color_mask, enabled_color_targets};

    #[test]
    fn rt0_is_bound_when_its_nibble_is_clear() {
        assert_eq!(enabled_color_targets(0), 1);
        assert_eq!(enabled_color_targets(0x000F), 1);
    }

    #[test]
    fn the_count_runs_through_the_last_nibble_that_writes() {
        assert_eq!(enabled_color_targets(0x00F0), 2);
        assert_eq!(enabled_color_targets(0x0F00), 3);
        assert_eq!(enabled_color_targets(0xF000), 4);
    }

    #[test]
    fn the_mask_keeps_only_the_bound_targets() {
        assert_eq!(bound_color_mask(0xFFFF, 1), 0x000F);
        assert_eq!(bound_color_mask(0xFFFF, 2), 0x00FF);
        assert_eq!(bound_color_mask(0, 4), 0);
    }

    fn key(base: u32, format: u32) -> super::super::TargetKey {
        super::super::TargetKey {
            base,
            format,
            pitch: 80,
            samples: 4,
            msaa: 2,
        }
    }

    #[test]
    fn an_attachment_keeps_its_place_and_takes_the_pass_layout() {
        let place = key(0x100, 6);
        let layout = super::super::TargetKey {
            base: 0,
            format: 0,
            pitch: 160,
            samples: 1,
            msaa: 0,
        };
        let bound = super::color_attachment(place, layout);
        assert_eq!(bound.base, place.base);
        assert_eq!(bound.format, place.format);
        assert_eq!(bound.pitch, layout.pitch);
        assert_eq!(bound.samples, layout.samples);
        assert_eq!(bound.msaa, layout.msaa);
    }

    #[test]
    fn a_repeated_edram_key_ends_the_list_before_later_targets() {
        let first = key(0, 6);
        let later = key(0x200, 6);
        let (keys, count) = super::take_unique_targets(&[first, first, later]);
        assert_eq!(count, 1);
        assert_eq!(keys[0], Some(first));
        assert_eq!(keys[1], None);
    }
}
