// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Sampling a texture that a resolve already holds, including partial and parked images.

use super::*;

impl VulkanRenderer {
    /// Whether the cached texture `key` was written since its copy: by its memory's write
    /// count when the bus keeps one (no lock), else `take_dirty`.
    pub(super) fn texture_dirty(
        &mut self,
        bus: &mut dyn GpuBus,
        key: &crate::texture_cache_log::Key,
        address: u32,
        bytes: u32,
    ) -> bool {
        let dirty = |bus: &mut dyn GpuBus, address: u32, bytes: u32, known: Option<u32>| {
            if bus.has_gpu_read(address, bytes) {
                return true;
            }
            match bus.range_version(address, bytes) {
                Some(version) => known != Some(version),
                None => bus.take_dirty(address, bytes),
            }
        };
        let submission = self.submissions;
        let frame = self.frames;
        let mut scratch = std::mem::take(&mut self.source_scratch);
        let is_dirty = {
            let texture = self.textures.get_mut(key).expect("cached texture");
            let base_dirty = if let Some(sparse) = texture.sparse_base.as_mut() {
                sparse.is_dirty(bus, submission, &mut scratch)
            } else if texture.volatility.is_polled(frame) {
                texture.volatility.is_dirty(bus, address, bytes, submission)
            } else {
                let changed = dirty(bus, address, bytes, texture.version);
                if changed
                    && texture.mips.is_none()
                    && texture.sparse_mips.is_none()
                    && bus.range_version(address, bytes).is_some()
                    && bus.physical_bytes(address, bytes as usize).is_some()
                {
                    texture.volatility.note_write(frame);
                }
                changed
            };
            let full_mips_dirty = !base_dirty
                && texture
                    .mips
                    .is_some_and(|(mip_address, mip_bytes, version)| {
                        dirty(bus, mip_address, mip_bytes, version)
                    });
            let sparse_mips_dirty = !base_dirty
                && !full_mips_dirty
                && texture
                    .sparse_mips
                    .as_mut()
                    .is_some_and(|sparse| sparse.is_dirty(bus, submission, &mut scratch));
            base_dirty || full_mips_dirty || sparse_mips_dirty
        };
        self.source_scratch = scratch;
        is_dirty
    }
    /// The order every copy of guest memory is made in: its version is read, then its pages
    /// are watched, then its bytes are read. A store counts only on a watched page and stops
    /// the watch: with the version read after the watch, a store landing between the two
    /// was already in the version kept for the copy and left the page unwatched, so no later
    /// store changed the version again and the copy passed for current for good. Fable II
    /// rewrites a 2048-byte table every frame; once caught so it was never uploaded again
    /// and the level was dark and blurred from then on (two phone runs of three).
    /// With the version read first, such a store makes the copy look written at its next
    /// use: copied once more than needed, never kept when stale.
    pub(super) fn version_then_watch(bus: &mut dyn GpuBus, address: u32, bytes: u32) -> Option<u32> {
        let version = bus.range_version(address, bytes);
        bus.watch_for_textures(address, bytes);
        version
    }
    /// Before a texture's memory is copied: writes from now on count (`GpuBus::watch`), and its
    /// write count before is the copy's (`version_then_watch`).
    pub(super) fn watch_texture(
        &mut self,
        bus: &mut dyn GpuBus,
        key: &crate::texture_cache_log::Key,
        address: u32,
        bytes: u32,
    ) {
        if let Some(texture) = self.textures.get_mut(key) {
            if texture.volatility.is_polled(self.frames) {
                if texture.volatility.checked_submission == self.submissions {
                    texture.version = None;
                    self.watched_version = None;
                    return;
                }
                if let Some(slice) = bus.physical_bytes(address, bytes as usize) {
                    texture
                        .volatility
                        .record_hash(self.submissions, bytes_hash(slice));
                    texture.version = None;
                    self.watched_version = None;
                    return;
                }
            }
        }
        let version = Self::version_then_watch(bus, address, bytes);
        self.watched_version = version;
        if let Some(texture) = self.textures.get_mut(key) {
            texture.version = version;
        }
    }
    /// The top-left `width` × `height` of the resolve output at `address` (in shader-read
    /// layout) as an image of its own, copied again after any resolve since the last copy
    /// The texture at `address` (`width` × `height`) made of `parts` of resolve outputs (or
    /// of the packed depth image there): copied again whenever a part's source was written.
    pub(super) fn cropped_texture(
        &mut self,
        address: u32,
        parts: &[Part],
        width: u32,
        height: u32,
        packed: bool,
    ) -> Result<Views, String> {
        self.cropped_texture_with(
            address,
            parts,
            width,
            height,
            packed,
            crate::copy::Clamp::None,
        )
    }
    /// `cropped_texture`, its texels converted on the way (`crate::copy::Clamp`): 7e3 bits
    /// go into a 2:10:10:10 image of their own
    pub(super) fn cropped_texture_with(
        &mut self,
        address: u32,
        parts: &[Part],
        width: u32,
        height: u32,
        packed: bool,
        convert: crate::copy::Clamp,
    ) -> Result<Views, String> {
        fn output(renderer: &VulkanRenderer, source: Source, packed: bool) -> &Resolved {
            match source {
                Source::Live(base) if packed => &renderer.packed_depth[&base],
                source => renderer.source(source),
            }
        }
        let format = if convert == crate::copy::Clamp::Float7e3Bits {
            vk::Format::A2B10G10R10_UNORM_PACK32
        } else {
            output(self, parts[0].source, packed).image.format
        };
        let wanted: Vec<(Part, u64)> = parts
            .iter()
            .map(|&part| (part, output(self, part.source, packed).version))
            .collect();
        // By format too: an output whose format changes within a frame (Fable II's 0EC73000,
        // 8:8:8:8 then 16:16:16:16 float) kept one image and made it again each time; every
        // image destroyed makes the slots forget their descriptor sets (189 made a frame)
        let key = (address, width, height, packed, format.as_raw());
        if let Some(cropped) = self.cropped.get(&key) {
            if cropped.copied == wanted && cropped.image.format == format {
                return Ok(Views::of(&cropped.image));
            }
        }
        if !crate::copy::FORMATS.contains(&format) {
            // Not drawable: the first source as it is (a depth output read whole)
            return Ok(Views::of(&output(self, parts[0].source, packed).image));
        }
        self.end_pass(PassEnd::CroppedTexture);
        if !self.cropped.contains_key(&key) {
            let image = self
                .context
                .output_image(
                    width,
                    height,
                    format,
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | TEST_READBACK,
                )
                .map_err(|e| e.to_string())?;
            self.cropped.insert(
                key,
                Cropped {
                    image,
                    layout: vk::ImageLayout::UNDEFINED,
                    copied: Vec::new(),
                },
            );
        }
        let mut sets = Vec::with_capacity(parts.len());
        for part in parts {
            let source = output(self, part.source, packed).image.view;
            let set = self.slot.descriptors.image_set(
                self.context.vk(),
                &mut self.slot_pools_added,
                ImageBindings::Copy(source),
                |device, pool| self.copier.set(device, pool, source, self.sampler),
            )?;
            sets.push(set);
        }
        let cropped = self.cropped.get_mut(&key).expect("made");
        self.rec.barrier(
            cropped.image.image,
            cropped.image.aspect,
            cropped.layout,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        );
        let (copier, view) = (self.copier, cropped.image.view);
        let mut store = attachment_sync::AttachmentStore::default();
        for (part, set) in parts.iter().zip(sets) {
            let area = vk::Rect2D {
                offset: vk::Offset2D {
                    x: 0,
                    y: part.to_y as i32,
                },
                extent: vk::Extent2D {
                    width,
                    height: part.rows,
                },
            };
            let delta = [0, part.from_y as i32 - part.to_y as i32];
            let dependency = store.rendering(
                cropped.image.image,
                cropped.image.aspect,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                true,
            );
            self.rec.commands(move |device, command| {
                attachment_sync::record(device, command, &[dependency]);
                copier.record(
                    device,
                    command,
                    set,
                    view,
                    format,
                    area,
                    delta,
                    1.0,
                    crate::copy::Gather::Texel,
                    convert,
                )
            });
        }
        self.rec.barrier(
            cropped.image.image,
            cropped.image.aspect,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        cropped.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        cropped.copied = wanted;
        let views = Views::of(&cropped.image);
        self.last_binding = None;
        self.last_textures = None;
        Ok(views)
    }
    /// The top `height` rows of the output (or packed depth image) at `address`
    pub(super) fn top_left(address: u32, height: u32) -> [Part; 1] {
        [Part {
            source: Source::Live(address),
            from_y: 0,
            to_y: 0,
            rows: height,
        }]
    }
    /// The output a part is read from
    pub(super) fn source(&self, source: Source) -> &Resolved {
        match source {
            Source::Live(address) => &self.resolved[&address],
            Source::Parked(key) => &self.parked[&key],
            Source::Packed(address) => &self.packed_depth[&address],
        }
    }
    pub(super) fn source_mut(&mut self, source: Source) -> &mut Resolved {
        match source {
            Source::Live(address) => self.resolved.get_mut(&address).expect("live output"),
            Source::Parked(key) => self.parked.get_mut(&key).expect("parked output"),
            Source::Packed(address) => self
                .packed_depth
                .get_mut(&address)
                .expect("packed depth"),
        }
    }
    /// After `area` of the output at `address` was written: those rows of memory are its own
    /// now and stale in every other output over them, parked ones too (`Resolved::stale`,
    /// `resolve_memory::stale_after`). Whole rows: the columns a resolve leaves are the
    /// pitch's padding past its width.
    pub(super) fn mark_written(&mut self, address: u32, area: vk::Rect2D) {
        let Some(owner) = self.resolved.get_mut(&address) else {
            return;
        };
        let y = area.offset.y.max(0) as u32;
        let writer = owner.memory;
        let writer_end = owner.write_end;
        let written = writer.rows(y, y + area.extent.height);
        owner.stale.remove(written);
        let others = self
            .resolved
            .iter_mut()
            .filter(|(&base, _)| base != address)
            .map(|(_, r)| r)
            .chain(self.parked.values_mut());
        for other in others {
            if let Some(stale) = stale_after(&writer, written, writer_end, &other.memory) {
                other.stale.add(stale);
                other.stale_version += 1;
            }
        }
    }
    pub(super) fn record_cached_texture_range(&mut self, address: u32, bytes: u32) {
        if bytes > 0 {
            self.cached_texture_ranges
                .add((address, address.saturating_add(bytes)));
        }
    }
    pub(super) fn refresh_resolve_ranges(&mut self) {
        let counts = (self.resolved.len(), self.parked.len());
        if !self.resolve_ranges_dirty && self.resolve_ranges_counts == Some(counts) {
            return;
        }
        self.resolve_ranges = Ranges::default();
        for r in self.resolved.values().chain(self.parked.values()) {
            self.resolve_ranges.add(r.memory.bytes());
        }
        self.resolve_ranges_dirty = false;
        self.resolve_ranges_counts = Some(counts);
    }
    pub(super) fn note_resolve_range(&mut self, bytes: (u32, u32)) {
        self.refresh_resolve_ranges();
        if !self.resolve_ranges.covers(bytes) {
            self.resolve_ranges.add(bytes);
            self.resolve_coverage_generation += 1;
        }
    }
    /// Returns whether physical byte range `bytes` overlaps any live or parked resolve output.
    pub(super) fn resolve_overlaps(&mut self, bytes: (u32, u32)) -> bool {
        self.refresh_resolve_ranges();
        self.resolve_ranges.intersects(bytes)
    }
    /// The numeric depth written together with the packed image at `address`, still at
    /// `version`: the live output there, or the one parked when a later resolve took its place.
    fn numeric_depth(&self, address: u32, version: u64) -> Option<&Resolved> {
        let same = |output: &Resolved| {
            output.image.format == vk::Format::R32_SFLOAT && output.version == version
        };
        self.resolved
            .get(&address)
            .filter(|output| same(output))
            .or_else(|| {
                self.parked.iter().find_map(|(key, output)| {
                    (key.0 == address && same(output)).then_some(output)
                })
            })
    }
    /// Packed depth images on this texture's rows. Each carries the stale mask of its numeric
    /// depth: the packed image's own mask stays empty, so it cannot say which of its rows
    /// memory still holds (Forza Horizon 2's 14C35000: a colour band parks the depth and leaves
    /// the car's rows to the packed bits).
    ///
    /// The images are copied out before the numeric lookup. That lookup borrows the resolve maps.
    fn packed_row_sources(
        &self,
        format: vk::Format,
        read: &Layout,
    ) -> Vec<(u32, Layout, u32, Ranges)> {
        let images: Vec<_> = self
            .packed_depth
            .iter()
            .filter(|(_, packed)| packed.image.format == format && packed.memory.same_rows(read))
            .map(|(&address, packed)| (address, packed.memory, packed.image.height, packed.version))
            .collect();
        images
            .into_iter()
            .filter_map(|(address, memory, height, version)| {
                let stale = self.numeric_depth(address, version)?.stale.clone();
                Some((address, memory, height, stale))
            })
            .collect()
    }
    /// Which resolve outputs hold the memory of the texture at `address` as it is now, row by
    /// row (`resolve_memory`). Memory is one: a resolve to an address inside an output as a band
    /// of it writes that output there (`resolve`), so a texture there reads it from that output;
    /// rows another output wrote since are read from that one, parked or not (Alone in the Dark
    /// resolves each band to one address, the last band 152 rows where the others wrote 224:
    /// rows 152-223 are the band before's, in the image parked when the destination grew).
    ///
    /// An 8:8:8:8 fetch of a depth resolve reads the packed bits for the rows the colour output
    /// no longer holds (`packed_row_sources`).
    /// Rows of resolve outputs that hold this texture, and how many of its rows none of them hold.
    fn texture_row_parts(
        &self,
        fetch: &FetchConstant,
        format: vk::Format,
        read: &Layout,
    ) -> (Vec<Part>, u32, u32, u32) {
        let row = read.row();
        let packed_rows = self.packed_row_sources(format, read);
        let sources = self
            .resolved
            .iter()
            .map(|(&base, r)| (Source::Live(base), r))
            .chain(self.parked.iter().map(|(&key, r)| (Source::Parked(key), r)));
        let mut candidates: Vec<(Source, Layout, u32, &Ranges)> = sources
            .filter(|(_, r)| r.image.format == format && r.memory.same_rows(read))
            .map(|(source, r)| (source, r.memory, r.image.height, &r.stale))
            .collect();
        for (address, memory, height, stale) in &packed_rows {
            candidates.push((Source::Packed(*address), *memory, *height, stale));
        }
        let mut parts: Vec<Part> = Vec::new();
        let mut missing = 0u32;
        let mut first_missing = 0u32;
        let mut last_missing = 0u32;
        if candidates.is_empty() {
            missing = fetch.height;
            last_missing = fetch.height.saturating_sub(1);
        } else {
            let mut y = 0;
            while y < fetch.height {
                let at = read.base.wrapping_add(y * row);
                // Two winners, scored apart. `colour` is any resolve that is not packed depth.
                // It wins this row whenever it still holds it. Packed depth is used only for a
                // row none of those hold, so a longer packed run cannot paint over current colour.
                let mut colour: Option<(Source, u32, u32)> = None;
                let mut packed: Option<(Source, u32, u32)> = None;
                for &(source, memory, height, stale) in &candidates {
                    if at < memory.base {
                        continue;
                    }
                    let from_y = (at - memory.base) / row;
                    if from_y >= height {
                        continue;
                    }
                    let Some(clear_end) = stale.clear_until(at) else {
                        continue;
                    };
                    let end = clear_end.min(memory.rows(0, height).1);
                    let rows = ((end - at) / row).min(fetch.height - y);
                    // The longest current run from this row. The same length keeps the earlier one.
                    let run = Some((source, from_y, rows));
                    if matches!(source, Source::Packed(_)) {
                        if packed.is_none_or(|(_, _, held)| rows > held) {
                            packed = run;
                        }
                    } else if colour.is_none_or(|(_, _, held)| rows > held) {
                        colour = run;
                    }
                }
                let Some((source, from_y, rows)) = colour.or(packed) else {
                    if missing == 0 {
                        first_missing = y;
                    }
                    last_missing = y;
                    missing += 1;
                    y += 1;
                    continue;
                };
                parts.push(Part {
                    source,
                    from_y,
                    to_y: y,
                    rows,
                });
                y += rows;
            }
        }
        (parts, missing, first_missing, last_missing)
    }

    pub(super) fn texture_parts(&mut self, fetch: &FetchConstant, address: u32) -> TextureParts {
        let exact = self.resolved.get(&address);
        let Some(format) = exact
            .map(|r| r.image.format)
            .or_else(|| resolve_format(fetch.format))
        else {
            return TextureParts::Memory;
        };
        // A texture at an output's own address takes its layout (Gears of War's 322-wide
        // bloom in its 352-wide output)
        let read = match exact {
            Some(r) => Layout {
                base: address,
                height: fetch.height,
                ..r.memory
            },
            None => Layout {
                base: address,
                pitch: fetch.width.next_multiple_of(tiling::TILE),
                height: fetch.height,
                texel_bytes: resolve_texel_bytes(fetch.format),
            },
        };
        if let Some(r) = exact {
            let whole = fetch.height <= r.image.height;
            // All its rows current there, or a linear texture (no blocks of rows to follow into
            // other outputs): the output itself
            if whole && (!fetch.tiled || !r.stale.intersects(read.line())) {
                return TextureParts::Outputs(Self::top_left(address, fetch.height).to_vec());
            }
        }
        if !fetch.tiled {
            return TextureParts::Memory;
        }
        let exact_present = exact.is_some();
        let whole_since = exact
            .filter(|r| r.image.width == read.pitch && r.image.height >= fetch.height)
            .map(|r| r.version);
        // No output over its memory: a texture of memory, as most are
        let bytes = read.bytes();
        let covered = exact_present || self.resolve_overlaps(bytes);
        if !covered {
            return TextureParts::Memory;
        }
        // Outputs resolved at whole tiles inside it, not as whole rows of it: cells of the
        // texture (Far Cry 3's 1024×1024 map of 64×64 cells, each resolved to its tile's
        // address: read from memory the map was empty and its ambient light black)
        // An output at its own address holds what was resolved to the whole of it: the cells
        // written since go into it
        if !exact_present || whole_since.is_some() {
            let cells: Vec<(u32, [u32; 2])> = self
                .resolved
                .iter()
                .filter(|(&base, r)| {
                    base != address
                        && r.image.format == format
                        && r.extent != [0; 2]
                        && whole_since.is_none_or(|since| r.version > since)
                })
                .filter_map(|(&base, r)| {
                    let written = Layout {
                        height: r.extent[1],
                        ..r.memory
                    };
                    read.place_tiles(&written, r.extent[0])
                        .map(|(x, y)| (base, [x, y]))
                })
                .collect();
            // One that is not whole rows of the texture makes it a texture of cells; the
            // outputs holding whole rows of it go into the one output with them
            let rows_only = |&(base, [x, _]): &(u32, [u32; 2])| {
                x == 0 && self.resolved[&base].extent[0] >= fetch.width
            };
            if !cells.iter().all(rows_only) {
                return TextureParts::Cells(cells);
            }
        }
        let (parts, missing, first_missing, last_missing) =
            self.texture_row_parts(fetch, format, &read);
        if missing == 0 {
            return TextureParts::Outputs(parts);
        }
        // Rows no output of this layout holds as they are now: memory was written there in
        // another layout (another pitch, or a surface starting inside a block of rows) or
        // never by the GPU. Outputs are not written to memory, so it cannot be read from there
        // either: the output at the address as it was (or memory) for the texture, named
        let exact = self.resolved.contains_key(&address);
        {
            use std::fmt::Write;
            self.note_scratch.clear();
            let _ = write!(
                self.note_scratch,
                "texture {}x{} format {}: {} of {} rows held by no resolve output of its layout as they are now ({})",
                fetch.width,
                fetch.height,
                fetch.format,
                missing,
                fetch.height,
                if exact {
                    "the output at its address as it was"
                } else {
                    "read from memory"
                }
            );
            self.record_note_scratch();
        }
        // In the app's log, first cases: the rows missing and the outputs over them
        static SEEN_FULL: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        static SEEN: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
        if !SEEN_FULL.load(std::sync::atomic::Ordering::Relaxed) {
            let mut seen = SEEN.lock().unwrap_or_else(|p| p.into_inner());
            if seen.len() >= 64 {
                SEEN_FULL.store(true, std::sync::atomic::Ordering::Relaxed);
            } else if !seen.contains(&address) {
                seen.push(address);
                if seen.len() >= 64 {
                    SEEN_FULL.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                let (first, last) = (first_missing, last_missing);
                let over: Vec<String> = self
                    .resolved
                    .iter()
                    .map(|(&base, r)| (format!("{base:08X}"), r))
                    .chain(
                        self.parked
                            .iter()
                            .map(|(key, r)| (format!("parked {:08X}", key.0), r)),
                    )
                    .filter(|(_, r)| overlap(r.memory.bytes(), bytes).is_some())
                    .map(|(name, r)| {
                        format!(
                            "{name} {}x{} {:?} pitch {} bytes {} stale {:?}",
                            r.image.width,
                            r.image.height,
                            r.image.format,
                            r.memory.pitch,
                            r.memory.texel_bytes,
                            r.stale
                        )
                    })
                    .collect();
                eprintln!(
                    "frame {}: texture {address:08X} {}x{} format {} ({format:?} pitch {} bytes {}): {} rows from {first} to {last} held by no output of its layout; outputs over its memory: {over:?}",
                    self.frames,
                    fetch.width,
                    fetch.height,
                    fetch.format,
                    read.pitch,
                    read.texel_bytes,
                    missing
                );
            }
        }
        if exact {
            return TextureParts::Outputs(Self::top_left(address, fetch.height).to_vec());
        }
        TextureParts::Memory
    }
    /// Makes one output of the texture at `address` whose `cells` were resolved each to its own
    /// address inside it (`TextureParts::Cells`): what each wrote goes to its place, the cells'
    /// outputs go, and later resolves there are places in this one (`Resolved::whole_texture`).
    /// The rest of the texture's memory is not read into it (reported).
    pub(super) fn adopt_cells(
        &mut self,
        bus: &mut dyn GpuBus,
        fetch: &FetchConstant,
        address: u32,
        cells: &[(u32, [u32; 2])],
    ) -> Result<(), String> {
        let first = &self.resolved[&cells[0].0];
        let (format, swapped, cell_writeback) = (first.image.format, first.swapped, first.writeback);
        let memory = Layout {
            base: address,
            height: fetch.height,
            ..first.memory
        };
        self.end_pass(PassEnd::CroppedTexture);
        self.resolved_writes += 1;
        self.resolved_generation += 1;
        if let Some(whole) = self.resolved.get_mut(&address) {
            // Resolved to as a whole before (`texture_parts`): the cells go over that
            whole.whole_texture = true;
            whole.version = self.resolved_writes;
            if whole.writeback.is_none() {
                whole.writeback = cell_writeback.map(|wb| ResolveWriteback {
                    width: whole.image.width,
                    height: whole.image.height,
                    ..wb
                });
            }
        } else {
            let image = self
                .context
                .output_image(
                    memory.pitch,
                    memory.height,
                    format,
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                )
                .map_err(|e| e.to_string())?;
            self.outputs_made[0] += 1;
            self.clear_new_image(image.image);
            let mut whole = Resolved::new(
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                self.resolved_writes,
                memory,
            );
            whole.stale = Ranges::default();
            whole.swapped = swapped;
            whole.whole_texture = true;
            whole.extent = [memory.pitch, memory.height];
            whole.writeback = cell_writeback.map(|wb| ResolveWriteback {
                width: memory.pitch,
                height: memory.height,
                ..wb
            });
            self.note_resolve_range(memory.bytes());
            self.resolved.insert(address, whole);
            self.resolve_ranges_counts = Some((self.resolved.len(), self.parked.len()));
            self.ignored_note(&format!(
                "texture {}x{} format {} made one output of the resolves at whole tiles inside it (the rest of its memory not read, cleared)",
                fetch.width, fetch.height, fetch.format
            ));
        }
        // The oldest first: where two wrote the same place the later one stays
        let mut cells = cells.to_vec();
        cells.sort_by_key(|(base, _)| self.resolved[base].version);
        for (base, [x, y]) in cells {
            let Some(cell) = self.resolved.remove(&base) else {
                continue;
            };
            self.resolve_ranges_dirty = true;
            if cell.layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                self.rec.barrier(
                    cell.image.image,
                    cell.image.aspect,
                    cell.layout,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            }
            let area = vk::Rect2D {
                offset: vk::Offset2D {
                    x: x as i32,
                    y: y as i32,
                },
                extent: vk::Extent2D {
                    width: cell.extent[0],
                    height: cell.extent[1],
                },
            };
            self.copy_by_drawing(DrawnCopy {
                source: cell.image.view,
                address,
                layer: None,
                area,
                delta: [-(x as i32), -(y as i32)],
                scale: 1.0,
                gather: crate::copy::Gather::Texel,
                clamp: crate::copy::Clamp::None,
            })?;
            // What the cell's resolve marked stale in the whole (`mark_written`) is there now
            let cell_rows = cell.memory.rows(0, cell.extent[1]);
            if let Some(whole) = self.resolved.get_mut(&address) {
                if let Some(stale) =
                    stale_after(&cell.memory, cell_rows, cell.write_end, &whole.memory)
                {
                    whole.stale.remove(stale);
                    whole.stale_version += 1;
                }
            }
            self.resolve_memory.remove(&base);
            self.discard_image(cell.image);
        }
        self.note_resolve_memory(bus, address, memory.write_end());
        if let Some(whole) = self.resolved.get(&address) {
            if whole.writeback.is_some() && whole.watched_bytes > 0 {
                bus.protect_gpu_read(address, whole.watched_bytes);
            }
        }
        self.last_binding = None;
        self.last_textures = None;
        Ok(())
    }
    /// Moves the resolve output at `address` aside (`parked`), by its format; one parked
    /// image of the same format there before goes away.
    pub(super) fn park(&mut self, address: u32) {
        // A resolve output appeared or went (`resolved_generation`)
        self.resolved_generation += 1;
        if let Some(old) = self.resolved.remove(&address) {
            let old_bytes = old.memory.bytes();
            let key = (address, old.image.format, old.image.width, old.image.height);
            if let Some(replaced) = self.parked.insert(key, old) {
                if replaced.memory.bytes() != old_bytes {
                    self.resolve_ranges_dirty = true;
                }
                self.discard_image(replaced.image);
            }
        }
        // The least recently written goes when too many wait
        while self.parked.len() > PARKED_LIMIT {
            let oldest = self
                .parked
                .iter()
                .min_by_key(|(_, parked)| parked.version)
                .map(|(key, _)| *key);
            let Some(old) = oldest.and_then(|key| self.parked.remove(&key)) else {
                break;
            };
            self.resolve_ranges_dirty = true;
            self.discard_image(old.image);
        }
    }
    /// After a resolve into `address`, watch through the last guest page written by the
    /// copy. Earlier bands of the same image stay watched.
    pub(super) fn note_resolve_memory(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        copied_end: u32,
    ) {
        let Some(resolved) = self.resolved.get_mut(&address) else {
            return;
        };
        // The destination pitch and height describe addressing, not ownership.
        // A tile at the right edge can have the full pitch but only a few columns.
        let bytes = copied_end
            .saturating_sub(address)
            .max(resolved.watched_bytes)
            .min(frey_gpu::bus::PHYSICAL_MASK + 1 - address);
        resolved.watched_bytes = bytes;
        // For textures: a CPU write changes the texture epoch, so memoized views of the output
        // (`texture`) are looked up again and find it overwritten
        let version = Self::version_then_watch(bus, address, bytes);
        self.resolve_memory.insert(address, (bytes, version));
    }
    /// Whether the CPU wrote the memory of the resolve output at `address` since the resolve;
    /// if so the output (and one parked there) is dropped, so the texture there is read from
    /// memory again. Forza Horizon 2: after its level loads, textures streamed into memory that
    /// loading-screen resolves had used were drawn as those black outputs (live run black,
    /// a replay of the same frame, starting without outputs, fine).
    pub(super) fn resolve_overwritten(&mut self, bus: &mut dyn GpuBus, address: u32) -> bool {
        let Some(&(bytes, version)) = self.resolve_memory.get(&address) else {
            return false;
        };
        let written = match version {
            Some(version) => bus.range_version(address, bytes) != Some(version),
            None => bus.take_dirty(address, bytes),
        };
        // Debugging (env FREY_DROP_OUTPUT=<hex address>): that output taken as written by the CPU
        static DROP: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        let forced = *DROP.get_or_init(|| {
            std::env::var("FREY_DROP_OUTPUT")
                .ok()
                .and_then(|v| u32::from_str_radix(&v, 16).ok())
        }) == Some(address);
        if !written && !forced {
            return false;
        }
        self.resolve_memory.remove(&address);
        self.cpu_read_targets.remove(&address);
        self.resolve_ranges_dirty = true;
        // A resolve output appeared or went (`resolved_generation`)
        self.resolved_generation += 1;
        if let Some(old) = self.resolved.remove(&address) {
            self.discard_image(old.image);
        }
        if let Some(old) = self.packed_depth.remove(&address) {
            self.discard_image(old.image);
        }
        let parked: Vec<_> = self
            .parked
            .keys()
            .filter(|key| key.0 == address)
            .copied()
            .collect();
        for key in parked {
            if let Some(old) = self.parked.remove(&key) {
                self.discard_image(old.image);
            }
        }
        self.unprotect_if_clear(bus, address, bytes);
        self.overwritten_outputs += 1;
        self.last_binding = None;
        self.last_textures = None;
        true
    }
    /// Puts back the parked output at `address` of `format` if it has this size (the current
    /// one there is parked in its place); false if there is none to reuse.
    pub(super) fn unpark(&mut self, address: u32, format: vk::Format, width: u32, height: u32) -> bool {
        let Some(mut output) = self.parked.remove(&(address, format, width, height)) else {
            return false;
        };
        self.park(address);
        self.resolved_writes += 1;
        output.version = self.resolved_writes;
        // A resolve output appeared or went (`resolved_generation`)
        self.resolved_generation += 1;
        self.resolved.insert(address, output);
        true
    }
    pub(super) fn draw_texture(
        &mut self,
        bus: &mut dyn GpuBus,
        texture: TextureBinding,
        words: [u32; 6],
        draw: &Draw,
        stage: &str,
    ) -> Result<DrawTexture, String> {
        let constant = texture.constant;
        let mut image = words;
        image[3] = texture.sampler.image_word(words[3]);
        let classified = self.texture_words_classified(bus, image).inspect_err(|reason| {
            if debug().log_dropped_draws {
                static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                    eprintln!(
                        "dropped draw {} frame {} {stage} t{constant} vs {:016x} ps {:016x} descriptor {:08X?}: {reason}",
                        self.draws, self.frames, draw.vertex_hash, draw.pixel_hash, words
                    );
                }
            }
        })?;
        let mut sampler = words;
        sampler[3] = self.samplers.compatible_filter_word(
            &self.context.device,
            classified.view.format,
            words[3],
            texture.sampler.effective_word(words[3]),
        );
        Ok(DrawTexture {
            binding: (
                classified.view.handle,
                self.samplers.get(&self.context.device, &sampler)?,
            ),
            memory_only: classified.memory_only,
        })
    }
    /// `texture_uncached`, answered from `texture_memo` when the same fetch constant was asked
    /// since nothing it depends on changed: no watched memory written (the bus's write epoch),
    /// no texture image made or replaced, no image destroyed. Memory textures only (resolve
    /// outputs, cubes and volumes always go the long way). The long way checked the texture's
    /// memory and looked up several maps for every texture of every draw (12 % of the GPU
    /// thread in Fable II, the same few textures drawn with thousands of times a frame)
    /// `TextureStamp` now
    pub(super) fn texture_stamp(&self, bus: &dyn GpuBus) -> TextureStamp {
        self.texture_stamp_with_epoch(bus.texture_epoch())
    }
    pub(super) fn texture_stamp_with_epoch(&self, epoch: Option<u64>) -> TextureStamp {
        TextureStamp {
            epoch,
            texture_generation: self.texture_generation,
            view_generation: self.view_generation,
            resolved_generation: self.resolved_generation,
            resolve_coverage_generation: self.resolve_coverage_generation,
            resolved_writes: self.resolved_writes,
            resolved_states: self.resolved_states,
            float10_restoring: self.float10_restoring,
        }
    }
    /// Whether the texture of these fetch words is answered from the memos: all but a cube
    /// over resolve outputs (its faces copied again when one changes, which no stamp follows)
    pub(super) fn texture_memoizable(&self, words: &[u32; 6]) -> bool {
        let cube = (words[5] >> 9) & 3 == TEXTURE_DIMENSION_CUBE;
        if self.resolved_cubes.is_empty() && !cube {
            return true;
        }
        let address = frey_gpu::bus::physical_address(words[1] & 0xFFFF_F000);
        !self.resolved_cubes.contains_key(&address)
            && !(cube && self.resolved.contains_key(&address))
    }
    pub(super) fn timed_texture_uncached(
        &mut self,
        bus: &mut dyn GpuBus,
        words: [u32; 6],
    ) -> Result<(SampledView, TextureMemoKind), String> {
        let began = crate::frame_costs::now_nanos();
        let uploads = self.upload_reasons.iter().sum::<u64>();
        let submission = self.rec.submission_wait_nanos();
        let fence = self.fence_wait_nanos;
        let result = self.texture_uncached(bus, words);
        if self.upload_reasons.iter().sum::<u64>() != uploads {
            let elapsed = crate::frame_costs::now_nanos() - began;
            self.texture_upload_nanos += elapsed;
            let costs = &mut self.frame_costs.uploads;
            costs.submit_wait += self.rec.submission_wait_nanos() - submission;
            costs.fence_wait += self.fence_wait_nanos - fence;
            if elapsed > costs.longest.0 {
                let fetch = FetchConstant::decode(&words);
                let (width, height) = if (words[5] >> 9) & 3 == TEXTURE_DIMENSION_3D {
                    ((words[2] & 0x7FF) + 1, ((words[2] >> 11) & 0x7FF) + 1)
                } else {
                    (fetch.width, fetch.height)
                };
                costs.longest = (elapsed, fetch.format, width, height);
            }
        }
        result
    }
    #[cfg(test)]
    pub(super) fn texture(&mut self, bus: &mut dyn GpuBus, constant: u32) -> Result<vk::ImageView, String> {
        let base = reg::FETCH_CONSTANTS + 6 * constant;
        let words = std::array::from_fn(|i| bus.registers().get(base + i as u32));
        self.texture_words(bus, words).map(|view| view.handle)
    }
    #[cfg(test)]
    pub(super) fn texture_words(
        &mut self,
        bus: &mut dyn GpuBus,
        words: [u32; 6],
    ) -> Result<SampledView, String> {
        self.texture_words_classified(bus, words)
            .map(|classified| classified.view)
    }
    /// Whether a remembered texture view still matches the outputs and the memory epoch.
    fn texture_memo_current(&self, stamp: TextureMemoStamp, epoch: u64) -> bool {
        match stamp {
            TextureMemoStamp::Memory {
                texture_epoch,
                texture_generation,
                view_generation,
                resolve_coverage_generation,
                polled_submission,
            } => {
                texture_epoch == epoch
                    && texture_generation == self.texture_generation
                    && view_generation == self.view_generation
                    && resolve_coverage_generation == self.resolve_coverage_generation
                    && polled_submission.is_none_or(|sub| sub == self.submissions)
            }
            TextureMemoStamp::WholeResolve {
                address,
                version,
                stale_version,
                texture_epoch,
                view_generation,
            } => {
                texture_epoch == epoch
                    && view_generation == self.view_generation
                    && self.resolved.get(&address).is_some_and(|r| {
                        r.version == version
                            && r.stale_version == stale_version
                            && r.layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    })
            }
            TextureMemoStamp::PackedDepth {
                address,
                version,
                swapped,
                texture_epoch,
                view_generation,
            } => {
                texture_epoch == epoch
                    && view_generation == self.view_generation
                    && self.resolved.get(&address).is_some_and(|r| {
                        r.image.format == vk::Format::R32_SFLOAT && r.version == version
                    })
                    && self.packed_depth.get(&address).is_some_and(|p| {
                        p.version == version
                            && p.swapped == swapped
                            && p.layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    })
            }
            TextureMemoStamp::CroppedResolve {
                sources,
                count,
                resolved_generation,
                texture_epoch,
                view_generation,
            } => {
                texture_epoch == epoch
                    && view_generation == self.view_generation
                    && resolved_generation == self.resolved_generation
                    && sources[..usize::from(count)].iter().all(
                        |&(addr, version, stale_version)| {
                            self.resolved.get(&addr).is_some_and(|r| {
                                r.version == version && r.stale_version == stale_version
                            })
                        },
                    )
            }
            TextureMemoStamp::Full(at, polled_sub) => {
                at == self.texture_stamp_with_epoch(Some(epoch))
                    && polled_sub.is_none_or(|sub| sub == self.submissions)
            }
        }
    }

    /// The memo stamp for a texture looked up just now. A source that moved during the
    /// lookup is stamped as the whole frame.
    fn remembered_texture_stamp(
        &self,
        kind: TextureMemoKind,
        epoch: u64,
        stamp: TextureStamp,
    ) -> TextureMemoStamp {
        match kind {
            TextureMemoKind::Memory { polled } => TextureMemoStamp::Memory {
                texture_epoch: epoch,
                texture_generation: stamp.texture_generation,
                view_generation: stamp.view_generation,
                resolve_coverage_generation: stamp.resolve_coverage_generation,
                polled_submission: polled.then_some(self.submissions),
            },
            TextureMemoKind::WholeResolve(address) => match self.resolved.get(&address) {
                Some(r) if r.layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => {
                    TextureMemoStamp::WholeResolve {
                        address,
                        version: r.version,
                        stale_version: r.stale_version,
                        texture_epoch: epoch,
                        view_generation: stamp.view_generation,
                    }
                }
                _ => TextureMemoStamp::Full(stamp, None),
            },
            TextureMemoKind::PackedDepth(address) => {
                match (self.resolved.get(&address), self.packed_depth.get(&address)) {
                    (Some(r), Some(p))
                        if r.image.format == vk::Format::R32_SFLOAT
                            && p.version == r.version
                            && p.layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL =>
                    {
                        TextureMemoStamp::PackedDepth {
                            address,
                            version: p.version,
                            swapped: p.swapped,
                            texture_epoch: epoch,
                            view_generation: stamp.view_generation,
                        }
                    }
                    _ => TextureMemoStamp::Full(stamp, None),
                }
            }
            TextureMemoKind::CroppedResolve { sources, count } => {
                let mut stamped = [(0u32, 0u64, 0u64); MAX_MEMO_RESOLVE_PARTS];
                let mut all_live = true;
                for (slot, &addr) in stamped
                    .iter_mut()
                    .zip(&sources[..usize::from(count)])
                {
                    match self.resolved.get(&addr) {
                        Some(r) => *slot = (addr, r.version, r.stale_version),
                        None => {
                            all_live = false;
                            break;
                        }
                    }
                }
                if all_live {
                    TextureMemoStamp::CroppedResolve {
                        sources: stamped,
                        count,
                        resolved_generation: stamp.resolved_generation,
                        texture_epoch: epoch,
                        view_generation: stamp.view_generation,
                    }
                } else {
                    TextureMemoStamp::Full(stamp, None)
                }
            }
            TextureMemoKind::Full { polled } => {
                TextureMemoStamp::Full(stamp, polled.then_some(self.submissions))
            }
        }
    }

    pub(super) fn texture_words_classified(
        &mut self,
        bus: &mut dyn GpuBus,
        words: [u32; 6],
    ) -> Result<ClassifiedView, String> {
        let Some(epoch) = bus.texture_epoch() else {
            return self
                .timed_texture_uncached(bus, words)
                .map(|(view, _)| ClassifiedView {
                    view,
                    memory_only: false,
                });
        };
        // Cubes made of resolve outputs go the long way (copied again when a face's version
        // changed, which no stamp here follows). A draw restoring a 7e3 surface reads its
        // outputs' numeric values rather than 7e3 bits and bypasses the memo.
        if !self.texture_memoizable(&words) || self.float10_restoring {
            self.texture_memo_misses[0] += 1;
            return self
                .timed_texture_uncached(bus, words)
                .map(|(view, _)| ClassifiedView {
                    view,
                    memory_only: false,
                });
        }
        let memo_key = texture_memo_key(words);
        if let Some(&(entry_stamp, view)) = self.texture_memo.get(&memo_key) {
            let memory_only = matches!(entry_stamp, TextureMemoStamp::Memory { .. });
            let valid = self.texture_memo_current(entry_stamp, epoch);
            if valid {
                self.texture_memo_hits += 1;
                return Ok(ClassifiedView { view, memory_only });
            }
            let epoch_changed = match entry_stamp {
                TextureMemoStamp::Memory { texture_epoch, .. }
                | TextureMemoStamp::WholeResolve { texture_epoch, .. }
                | TextureMemoStamp::PackedDepth { texture_epoch, .. }
                | TextureMemoStamp::CroppedResolve { texture_epoch, .. } => texture_epoch != epoch,
                TextureMemoStamp::Full(at, _) => at.epoch != Some(epoch),
            };
            self.texture_memo_misses[if epoch_changed { 2 } else { 3 }] += 1;
        } else {
            self.texture_memo_misses[4] += 1;
        }
        let stamp = self.texture_stamp_with_epoch(Some(epoch));
        let (view, kind) = self.timed_texture_uncached(bus, words)?;
        let memoizable = self.texture_memoizable(&words);
        let memory_only = memoizable && matches!(kind, TextureMemoKind::Memory { .. });
        // Stored with the stamp from before the call: a write during it leaves it stale
        if memoizable {
            if self.texture_memo.len() >= TEXTURE_MEMO_ENTRIES {
                self.texture_memo.clear();
            }
            let entry_stamp = self.remembered_texture_stamp(kind, epoch, stamp);
            self.texture_memo.insert(memo_key, (entry_stamp, view));
        }
        Ok(ClassifiedView { view, memory_only })
    }
    pub(super) fn texture_memory_result(
        &mut self,
        view: SampledView,
        key: &crate::texture_cache_log::Key,
        address: u32,
        bytes: u32,
    ) -> (SampledView, TextureMemoKind) {
        let frame = self.frames;
        let (polled, mip_span) = self.textures.get(key).map_or((false, None), |texture| {
            let mip = texture
                .mips
                .map(|(a, b, _)| (a, a.saturating_add(b)))
                .or_else(|| {
                    texture
                        .sparse_mips
                        .as_ref()
                        .map(|s| (s.address, s.address.saturating_add(s.bytes)))
                });
            (texture.is_polled(frame), mip)
        });
        let overlaps = self.resolve_overlaps((address, address.saturating_add(bytes)))
            || mip_span.is_some_and(|range| self.resolve_overlaps(range));
        let kind = if overlaps {
            TextureMemoKind::Full { polled }
        } else {
            TextureMemoKind::Memory { polled }
        };
        (view, kind)
    }

}
