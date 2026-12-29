// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Sampling a texture that a resolve already holds, including partial and parked images.

use super::*;

pub(super) fn texture_layout(fetch: &FetchConstant, address: u32) -> Layout {
    Layout {
        base: address,
        pitch: fetch.pitch.max(fetch.width).next_multiple_of(tiling::TILE),
        height: fetch.height,
        texel_bytes: resolve_texel_bytes(fetch.format),
    }
}

/// Formats that preserve a complete 32-bit word for a 2:10:10:10 fetch.
/// Other guest layouts may also be backed by RGBA8 but store fewer bytes per texel.
pub(super) fn word_2101010(fetch: u32, format: vk::Format, bytes: u32) -> bool {
    bytes == 4
        && matches!(fetch, FORMAT_2_10_10_10 | FORMAT_2_10_10_10_AS_16_16_16_16)
        && matches!(
            format,
            vk::Format::R8G8B8A8_UNORM | vk::Format::A2B10G10R10_UNORM_PACK32
        )
}

/// Complete an ordered list of current bands with the original output in
/// uncovered rows. No fallback overlaps a band written by a newer resolve.
fn fill_row_gaps(address: u32, height: u32, parts: Vec<Part>) -> Vec<Part> {
    let fallback = |start, end| Part {
        source: Source::Live(address),
        from_y: start,
        to_y: start,
        rows: end - start,
    };
    let mut filled = Vec::with_capacity(parts.len() + 1);
    let mut y = 0;
    for part in parts {
        if part.to_y > y {
            filled.push(fallback(y, part.to_y));
        }
        y = part.to_y + part.rows;
        filled.push(part);
    }
    if y < height {
        filled.push(fallback(y, height));
    }
    filled
}

impl VulkanRenderer {
    /// The order every copy of guest memory is made in: its version is read, then its pages
    /// are watched, then its bytes are read. A store counts only on a watched page and stops
    /// the watch: with the version read after the watch, a store landing between the two
    /// was already in the version kept for the copy and left the page unwatched, so no later
    /// store changed the version again and the copy passed for current for good. Fable II
    /// rewrites a 2048-byte table every frame; once caught so it was never uploaded again
    /// and the level was dark and blurred from then on (two phone runs of three).
    /// With the version read first, such a store makes the copy look written at its next
    /// use: copied once more than needed, never kept when stale.
    pub(super) fn version_then_watch(
        bus: &mut dyn GpuBus,
        address: u32,
        bytes: u32,
    ) -> Option<u32> {
        bus.watch_versioned(frey_gpu::bus::Watched::Textures, address, bytes)
    }
    /// Before a texture's memory is copied: writes from now on count (`GpuBus::watch`), and its
    /// write count before is the copy's (`version_then_watch`). A polled texture may
    /// have armed the watch already, before its comparison.
    pub(super) fn watch_texture(
        &mut self,
        bus: &mut dyn GpuBus,
        key: &crate::texture_cache_log::Key,
        address: u32,
        bytes: u32,
    ) {
        self.watched_version = match self.hash_polled_texture(bus, key, address, bytes) {
            Some(sample) => sample.version,
            None => Self::version_then_watch(bus, address, bytes),
        };
    }

    /// Takes the hash of a polled texture's memory, unless `Texture::is_dirty` just did.
    fn hash_polled_texture(
        &mut self,
        bus: &mut dyn GpuBus,
        key: &crate::texture_cache_log::Key,
        address: u32,
        bytes: u32,
    ) -> Option<PolledHash> {
        let (frame, submission) = (self.frames, self.submissions);
        let texture = self
            .textures
            .get_mut(key)
            .filter(|texture| texture.bytes == bytes && texture.volatility.is_polled(frame))?;
        if let Some(sample) = texture
            .volatility
            .changed
            .filter(|taken| taken.submission == submission)
        {
            return Some(sample);
        }
        let memory = bus.physical_bytes(address, bytes as usize)?;
        let sample = PolledHash {
            submission,
            hash: texture.polled_hash(memory),
            version: None,
        };
        texture.volatility.changed = Some(sample);
        Some(sample)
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
            CropConversion::Uniform(crate::copy::Clamp::None),
        )
    }
    /// `cropped_texture`, its texels converted on the way (`crate::copy::Clamp`): 7e3 bits
    /// and 8:8:8:8 words read as 2:10:10:10 go into a 2:10:10:10 image of their own
    pub(super) fn cropped_texture_with(
        &mut self,
        address: u32,
        parts: &[Part],
        width: u32,
        height: u32,
        packed: bool,
        convert: CropConversion,
    ) -> Result<Views, String> {
        fn output(renderer: &VulkanRenderer, source: Source, packed: bool) -> &Resolved {
            match source {
                Source::Live(base) if packed => &renderer.packed_depth[&base],
                source => renderer.source(source),
            }
        }
        use crate::copy::Clamp;
        let format = match convert {
            CropConversion::Uniform(Clamp::Biased(_)) => vk::Format::R16G16B16A16_SFLOAT,
            CropConversion::Words2101010
            | CropConversion::Uniform(
                Clamp::Float7e3Bits | Clamp::Word8888As2101010 | Clamp::SwappedWord8888As2101010,
            ) => vk::Format::A2B10G10R10_UNORM_PACK32,
            _ => output(self, parts[0].source, packed).image.format,
        };
        let wanted: Vec<(Part, u64)> = parts
            .iter()
            .map(|&part| (part, output(self, part.source, packed).version))
            .collect();
        // By format too: an output whose format changes within a frame (Fable II's 0EC73000,
        // 8:8:8:8 then 16:16:16:16 float) kept one image and made it again each time; every
        // image destroyed makes the slots forget their descriptor sets (189 made a frame)
        let key = CropKey {
            address,
            width,
            height,
            packed,
            format,
            convert,
        };
        if let Some(cropped) = self.cropped.get(&key) {
            if cropped.copied == wanted {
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
            let part_output = output(self, part.source, packed);
            let view = SampledView::of(&part_output.image);
            let (source, conversion) = match convert {
                CropConversion::Uniform(clamp) => (view.handle, clamp),
                CropConversion::Words2101010 => match (view.format, part_output.swapped) {
                    (vk::Format::R8G8B8A8_UNORM, false) => (view.handle, Clamp::Word8888As2101010),
                    (vk::Format::R8G8B8A8_UNORM, true) => {
                        (view.handle, Clamp::SwappedWord8888As2101010)
                    }
                    (vk::Format::A2B10G10R10_UNORM_PACK32, false) => (view.handle, Clamp::None),
                    (vk::Format::A2B10G10R10_UNORM_PACK32, true) => {
                        (self.channel_view(view, [2, 1, 0, 3])?.handle, Clamp::None)
                    }
                    _ => return Err(format!("unexpected 2:10:10:10 source {:?}", view.format)),
                },
            };
            let set = self.slot.descriptors.image_set(
                self.context.vk(),
                &mut self.slot_pools_added,
                ImageBindings::Copy(source),
                |device, pool| self.copier.set(device, pool, source, self.sampler),
            )?;
            sets.push((set, conversion));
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
        for (part, (set, convert)) in parts.iter().zip(sets) {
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
            Source::Packed(address) => self.packed_depth.get_mut(&address).expect("packed depth"),
        }
    }
    /// Invalidate overlapping rows in other views for texture sampling.
    /// RAM writeback has finer ownership, tracked by `publish_resolve_rect`.
    /// Advance the version here too. Crops, cubes and packed depth all depend on it.
    pub(super) fn mark_written(&mut self, address: u32, area: vk::Rect2D) -> u64 {
        let owner = self
            .resolved
            .get_mut(&address)
            .expect("resolve destination");
        self.resolved_writes += 1;
        owner.version = self.resolved_writes;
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
        self.resolved_writes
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
                self.parked
                    .iter()
                    .find_map(|(key, output)| (key.0 == address && same(output)).then_some(output))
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
        // Halo 3 alternates packed colour and native normal rows at the same
        // pitch. A 2:10:10:10 fetch can read either as the original 32-bit word.
        let words = word_2101010(fetch.format, format, read.texel_bytes);
        let mut candidates: Vec<(Source, Layout, u32, &Ranges)> = sources
            .filter(|(_, r)| {
                (r.image.format == format
                    || (words && word_2101010(fetch.format, r.image.format, r.memory.texel_bytes)))
                    && r.memory.same_rows(read)
            })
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
            None => texture_layout(fetch, address),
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
                        .filter(|&(x, _)| x < fetch.width)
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
        static SEEN_FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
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
            // Keep the original fallback only in the gaps. For example, while
            // processing band two, the bottom half may not have been drawn yet.
            if self.resolved[&address].image.height >= fetch.height
                && parts
                    .iter()
                    .any(|p| self.source(p.source).image.format != format)
            {
                return TextureParts::Outputs(fill_row_gaps(address, fetch.height, parts));
            }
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
    ) -> Result<bool, String> {
        let first = &self.resolved[&cells[0].0];
        let (format, swapped, cell_writeback) =
            (first.image.format, first.swapped, first.writeback);
        // A cell's extent is its bottom-right corner. A cropped cell does
        // not own the pixels between its origin and the copy's top-left.
        // Validate the entire merge before changing any image or ownership.
        let Some(packing) = self
            .resolved
            .get(&address)
            .and_then(|r| r.writeback)
            .or(cell_writeback)
        else {
            return Ok(false);
        };
        let mut copies = Vec::with_capacity(cells.len());
        for &(base, [x, y]) in cells {
            let cell = &self.resolved[&base];
            let Some(wb) = cell.writeback else {
                return Ok(false);
            };
            if wb.info & (1 << 3) != 0 || !wb.same_packing(packing.info) {
                return Ok(false);
            }
            let Some(mut area) = wb.owned_area(cell.memory, &cell.pending_readback) else {
                return Ok(false);
            };
            area.offset.x += x as i32;
            area.offset.y += y as i32;
            copies.push((base, area, [-(x as i32), -(y as i32)]));
        }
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
                whole.writeback = cell_writeback;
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
            whole.writeback = cell_writeback;
            self.note_resolve_range(memory.bytes());
            self.resolved.insert(address, whole);
            self.resolve_ranges_counts = Some((self.resolved.len(), self.parked.len()));
            self.ignored_note(&format!(
                "texture {}x{} format {} made one output of the resolves at whole tiles inside it (the rest of its memory not read, cleared)",
                fetch.width, fetch.height, fetch.format
            ));
        }
        // The validated cells own disjoint guest bytes.
        for (base, area, delta) in copies {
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
            self.copy_by_drawing(DrawnCopy {
                source: cell.image.view,
                address,
                layer: None,
                area,
                delta,
                scale: 1.0,
                gather: crate::copy::Gather::Texel,
                clamp: crate::copy::Clamp::None,
            })?;
            // What the cell's resolve marked stale in the whole (`mark_written`) is there now
            let cell_rows = cell.memory.rows(0, cell.extent[1]);
            if let Some(whole) = self.resolved.get_mut(&address) {
                whole.pending_readback.union(cell.pending_readback);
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
        self.last_binding = None;
        self.last_textures = None;
        Ok(true)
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
    }

    /// Prefer a clean victim. If all parked images own guest bytes, save
    /// the oldest before evicting the only copy of those bytes.
    pub(super) fn trim_parked(&mut self, bus: &mut dyn GpuBus, limit: usize) -> Result<(), String> {
        while self.parked.len() > limit {
            let (&key, image) = self
                .parked
                .iter()
                .min_by_key(|(_, r)| (!r.pending_readback.is_empty(), r.version))
                .expect("above limit");
            if !image.pending_readback.is_empty() {
                self.materialize_gpu_range(bus, key.0, image.watched_bytes, true);
                if let Some(error) = self.rec.error() {
                    return Err(error);
                }
            }
            let old = self.remove_parked(key).expect("selected for eviction");
            self.resolve_ranges_dirty = true;
            self.discard_image(old.image);
        }
        Ok(())
    }
    /// Takes a parked output out; its depth and stencil bits go with it
    fn remove_parked(&mut self, key: (u32, vk::Format, u32, u32)) -> Option<Resolved> {
        if let Some(bits) = self.parked_depth.remove(&key) {
            self.discard_image(bits.image);
        }
        self.parked.remove(&key)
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
    pub(super) fn resolve_overwritten(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
    ) -> Result<bool, String> {
        let Some(&(bytes, version)) = self.resolve_memory.get(&address) else {
            return Ok(false);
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
            return Ok(false);
        }
        // The version covers the whole texture. A CPU store in a hole between
        // tiles invalidates the view, but the GPU may still own adjacent tiles.
        // Preserve them in RAM before releasing either the live or parked image.
        let mut span = bytes;
        let mut parked = Vec::new();
        for (&key, image) in &self.parked {
            if key.0 == address {
                span = span.max(image.watched_bytes);
                parked.push(key);
            }
        }
        self.materialize_gpu_range(bus, address, span, true);
        if let Some(error) = self.rec.error() {
            return Err(error);
        }
        self.resolve_memory.remove(&address);
        self.resolve_ranges_dirty = true;
        // A resolve output appeared or went (`resolved_generation`)
        self.resolved_generation += 1;
        if let Some(old) = self.resolved.remove(&address) {
            self.discard_image(old.image);
        }
        if let Some(old) = self.packed_depth.remove(&address) {
            self.discard_image(old.image);
        }
        for key in parked {
            if let Some(old) = self.remove_parked(key) {
                self.discard_image(old.image);
            }
        }
        self.unprotect_if_clear(bus, address, span);
        self.overwritten_outputs += 1;
        self.last_binding = None;
        self.last_textures = None;
        Ok(true)
    }
    /// Puts back the parked output at `address` of `format` if it has this size (the current
    /// one there is parked in its place); false if there is none to reuse.
    pub(super) fn unpark(
        &mut self,
        address: u32,
        format: vk::Format,
        width: u32,
        height: u32,
    ) -> bool {
        let key = (address, format, width, height);
        let Some(mut output) = self.parked.remove(&key) else {
            return false;
        };
        self.park(address);
        self.resolved_writes += 1;
        let version = std::mem::replace(&mut output.version, self.resolved_writes);
        if let Some(bits) = self.parked_depth.remove(&key) {
            self.set_packed_depth(address, bits);
        }
        // Its bits, back or never replaced
        if let Some(bits) = self.packed_depth.get_mut(&address) {
            if bits.version == version {
                bits.version = output.version;
            }
        }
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
        let image = sampled_image_words(words, texture.sampler);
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
        let mut sampler = image;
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
            reuse: classified.reuse,
        })
    }
}
