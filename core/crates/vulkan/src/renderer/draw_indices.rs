// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Index lists for Vulkan draws. The decoder and the cache use the same DMA
//! byte range. Auto lists and tessellation grids have no guest bytes to watch.

use super::*;

fn cacheable(draw: &Draw, exporting: bool) -> bool {
    use primitive::*;
    let auto = draw.source_select() == SOURCE_AUTO;
    (draw.source_select() == SOURCE_DMA || (auto && AUTO_INDEX_LISTS.with(|on| *on)))
        && draw.count() > 0
        && !exporting
        && draw.primitive() != RECTANGLE_LIST
        && (!is_patch(draw.primitive())
            || (debug().patch.is_none() && debug().log_patches.is_none()))
        && debug().dump_draw.is_none()
        && !debug().log_draw_state
}

impl PreparedList {
    fn new(
        topology: vk::PrimitiveTopology,
        maximum: Option<u32>,
        list: &[u32],
        range: Option<index_cache::Range>,
    ) -> Self {
        Self {
            topology,
            maximum,
            lowest: list.iter().copied().min().unwrap_or(0),
            range,
        }
    }

    /// A list found in the index cache
    fn kept(entry: vertex_cache::Entry<index_cache::Prepared>) -> Self {
        Self {
            topology: entry.data.topology,
            maximum: entry.data.maximum,
            lowest: entry.data.minimum,
            range: Some(entry.data.range(entry.offset, entry.words)),
        }
    }
}

impl VulkanRenderer {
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

    /// A cache hit needs no CPU list. On a miss, keep the decoded indices
    /// available even if there is no room in the GPU cache.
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
        let kept = cacheable(draw, exporting);
        if tessellated || (kept && is_patch(draw.primitive())) {
            return self.prepared_patch_list(bus, draw, words, source, tessellated);
        }
        if !kept {
            self.index_lists_unkept[(draw.source_select() & 3) as usize] += 1;
            return Self::uncached_indices(bus, draw, words, source);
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
            tessellation: [0; 3],
            grid: 0,
        };
        if draw.source_select() == SOURCE_AUTO {
            // No guest address is u32::MAX. An auto list cannot alias a buffer.
            let key = index_key(u32::MAX, false, 0);
            if let Some(entry) = self.index_cache.lookup(key, 0, self.submissions) {
                source.clear();
                self.auto_lists_reused += 1;
                return Ok(PreparedList::kept(entry));
            }
            let (topology, maximum) = Self::indices(bus, draw, words, source)?;
            return Ok(self.keep_index_list(key, 0, None, topology, maximum, source));
        }
        let dma = crate::geometry::DmaIndices::from_draw(draw);
        let key = index_key(dma.base, draw.index_32(), dma.swap);
        let epoch = bus.gpu_epoch();
        match self.lookup_dma_indices(bus, key, dma, epoch) {
            index_cache::Found::Hit(entry) => {
                source.clear();
                Ok(PreparedList::kept(entry))
            }
            index_cache::Found::Unkept => Self::uncached_indices(bus, draw, words, source),
            index_cache::Found::Miss(version) => {
                let (topology, maximum) = Self::indices(bus, draw, words, source)?;
                Ok(self.keep_index_list(key, version, epoch, topology, maximum, source))
            }
        }
    }

    /// A cacheable miss must arm the write watch before the caller reads the list.
    fn lookup_dma_indices(
        &mut self,
        bus: &mut dyn GpuBus,
        key: index_cache::Key,
        dma: crate::geometry::DmaIndices,
        epoch: Option<u64>,
    ) -> index_cache::Found {
        let (start, bytes) = (dma.start, dma.bytes);
        // A checked epoch can reuse the list without querying the byte range.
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
            index_cache::Found::Miss(version) => version,
            other => return other,
        };
        if self
            .index_cache
            .observe_before_watch(start, bytes, self.frames, |page| {
                bus.range_version(page << 12, 4096)
            })
        {
            return index_cache::Found::Unkept;
        }
        // The version, then the watch, then the read (`version_then_watch`)
        let version = bus.range_version(start, bytes).unwrap_or(version);
        let began = crate::frame_costs::now_nanos();
        bus.watch_as(frey_gpu::bus::Watched::Indices, start, bytes);
        WATCH_NANOS[0].fetch_add(
            crate::frame_costs::now_nanos().saturating_sub(began),
            std::sync::atomic::Ordering::Relaxed,
        );
        index_cache::Found::Miss(version)
    }

    /// A quad patch draw's list from guest memory, kept by its grid: the list depends only on
    /// each patch's number and segments (`geometry::patch_cells`), so the few raw values are
    /// read for every draw and the grid is made only for a new shape. Fable II's adaptive
    /// terrain factors come from memory exports written every frame, yet round to the same
    /// segments: made for every draw, their grids were ~1 ms of the GPU thread a frame
    fn prepared_patch_list(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        words: &mut Vec<u32>,
        source: &mut Vec<u32>,
        tessellated: bool,
    ) -> Result<PreparedList, String> {
        let quad = draw.primitive() == primitive::QUAD_PATCH;
        let tessellation = if primitive::is_patch(draw.primitive()) {
            let r = bus.registers();
            [
                r.get(reg::VGT_HOS_CNTL) & TESS_MODE_MASK,
                r.get(reg::VGT_HOS_MIN_TESS_LEVEL),
                r.get(reg::VGT_HOS_MAX_TESS_LEVEL),
            ]
        } else {
            [0; 3]
        };
        crate::geometry::read_indices(bus, draw, words, source)?;
        let offset = bus.registers().get(reg::VGT_INDX_OFFSET);
        // Adaptive draws' values are edge factors: no offset (`geometry::indices`)
        if tessellation[0] != TESS_MODE_ADAPTIVE && offset != 0 {
            for index in source.iter_mut() {
                *index = index.wrapping_add(offset);
            }
        }
        let template = match source.as_slice() {
            &[patch] if quad && !tessellated && tessellation[0] != TESS_MODE_ADAPTIVE => {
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
        let cells = crate::geometry::patch_cells(bus, source, draw.primitive());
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
            state: index_cache::Key::state(false, 0, draw.primitive()) | (tessellated as u32) << 31,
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
            if quad {
                crate::geometry::patch_grid(&cells, true, source);
            } else {
                crate::geometry::triangle_patch_grid(&cells, source);
            }
            vk::PrimitiveTopology::TRIANGLE_LIST
        };
        let maximum = source.iter().copied().max();
        Ok(self.keep_index_list(key, 0, None, topology, maximum, source))
    }

    fn uncached_indices(
        bus: &mut dyn GpuBus,
        draw: &Draw,
        words: &mut Vec<u32>,
        source: &mut Vec<u32>,
    ) -> Result<PreparedList, String> {
        let (topology, maximum) = Self::indices(bus, draw, words, source)?;
        Ok(PreparedList::new(topology, maximum, source, None))
    }

    fn keep_index_list(
        &mut self,
        key: index_cache::Key,
        version: u32,
        checked: Option<u64>,
        topology: vk::PrimitiveTopology,
        maximum: Option<u32>,
        source: &[u32],
    ) -> PreparedList {
        let mut list = PreparedList::new(topology, maximum, source, None);
        if source.is_empty() {
            return list;
        }
        let words = source.len() as u32;
        let Some(offset) = self.index_cache.place(key, words, self.retired) else {
            return list;
        };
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
            minimum: list.lowest,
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
        list.range = Some(data.range(offset, words));
        list
    }
}
