// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! EDRAM resolves (`RB_MODECONTROL` copy) and copying resolve images back to guest memory.

use super::*;

/// How a colour resolve stores its texels.
///
/// 16:16 and 16:16:16:16 fixed are kept as half floats, so a resolve clamps as memory would, to
/// RB_COPY_DEST_INFO's number format (bits 13-15: 0 unsigned, 1 signed normalized; Xenos, not
/// in the a2xx rnndb). Gears of War 3's menu blurs a mask through three such outputs every
/// frame from the last frame's; unclamped it grew without bound and rectangles of runaway
/// values darkened the screen. A 7e3 surface's copy holds what the surface does: blending
/// saturates it at 31.875, half floats do not.
///
/// Number format 2 stores unsigned 16-bit integers (`Clamp::Unsigned16Integer`; inferred, not
/// in a document here: Far Cry 3 resolves its 7e3 scene so with bias +11, which maps the 7e3
/// range's 31.875 to 65280, and reads it with an integer fetch times 2^-14; kept as the scaled
/// values the fetch's range made them 65535 times too large, the exposure the game adapts to
/// that brightness went to zero and the scene black).
///
/// `None` is a fixed-point resolve whose number format is not one of those three. The caller
/// notes it and stores the texels unclamped.
/// A colour resolve's copy: where it reads, where it lands, and how the texels are stored.
struct ColorResolveCopy {
    target: TargetKey,
    control: u32,
    address: u32,
    area: vk::Rect2D,
    delta: [i32; 2],
    scale: f32,
    clamp: crate::copy::Clamp,
    /// The source rectangle before it was placed into the output. Tiles another image holds
    /// of it are claimed back into the surface the copy reads.
    source_rect: vk::Rect2D,
    source_y: u32,
}

/// Prints a resolve note the first time `key` is seen, and at most 64 distinct keys.
fn note_resolve_once(
    seen: &std::sync::Mutex<Vec<(u32, u32)>>,
    key: (u32, u32),
    message: impl FnOnce() -> String,
) {
    let mut seen = seen.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if seen.len() < 64 && !seen.contains(&key) {
        seen.push(key);
        eprintln!("{}", message());
    }
}

/// Resolve destinations start on 4 KiB boundaries
const RESOLVE_BASE_ALIGNMENT: u32 = 0x1000;

/// The destination's own size, and the part of the copy that lands inside it.
///
/// Height stops at the render-target limit. A tile of a larger image may come from a narrower
/// EDRAM surface: predicated tiling renders the screen in tiles side by side or stacked.
/// `None` means the rectangle starts past that destination.
pub(super) struct ColorResolveSpan {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) copy_width: u32,
    pub(super) copy_height: u32,
}

/// Where a copy that starts past its destination lands: the address moved on by the whole tiles
/// skipped, and the crop left inside the destination. Memory has no edge there, the tiled
/// address just runs on. UFC Undisputed 3 draws the six 64x64 faces of a cube side by side and
/// resolves face N from x = 64 N to base + 0x2000 N; the column adds the other 0x2000 N of the
/// 0x4000 between faces.
pub(super) fn destination_past_edge(
    address: u32,
    size: [u32; 2],
    crop: [u32; 2],
    texel_bytes: u32,
) -> (u32, [u32; 2]) {
    let [width, height] = size.map(|side| side.next_multiple_of(tiling::TILE));
    if width == 0 || height == 0 || (crop[0] < size[0] && crop[1] < size[1]) {
        return (address, crop);
    }
    let skipped = [crop[0] / width * width, crop[1] / height * height];
    let texels = skipped[0] * tiling::TILE + skipped[1] * width;
    let bytes = texels * texel_bytes;
    // Tiles of 1- and 2-byte texels move whole only in 4 KiB groups
    if bytes % RESOLVE_BASE_ALIGNMENT != 0 {
        return (address, crop);
    }
    (
        address + bytes,
        [crop[0] - skipped[0], crop[1] - skipped[1]],
    )
}

pub(super) fn color_resolve_span(
    dest_width: u32,
    dest_height: u32,
    crop: [u32; 2],
    copy: vk::Extent2D,
) -> Option<ColorResolveSpan> {
    let width = dest_width;
    let height = dest_height.min(TARGET_HEIGHT);
    let copy_width = width.saturating_sub(crop[0]).min(copy.width);
    let copy_height = height.saturating_sub(crop[1]).min(copy.height);
    (copy_width > 0 && copy_height > 0).then_some(ColorResolveSpan {
        width,
        height,
        copy_width,
        copy_height,
    })
}

/// The rectangle written into the output image. A band can land near the image's edge, so the
/// copy is cut to the texels that remain. `None` means it starts past the image.
pub(super) fn resolve_output_rect(
    dest_x: u32,
    dest_y: u32,
    copy_width: u32,
    copy_height: u32,
    image_width: u32,
    image_height: u32,
) -> Option<vk::Rect2D> {
    let width = copy_width.min(image_width.saturating_sub(dest_x));
    let height = copy_height.min(image_height.saturating_sub(dest_y));
    (width > 0 && height > 0).then_some(vk::Rect2D {
        offset: vk::Offset2D {
            x: dest_x as i32,
            y: dest_y as i32,
        },
        extent: vk::Extent2D { width, height },
    })
}

/// The image format a colour resolve stores, and whether it keeps 7e3 bits as half floats.
///
/// A 7e3 surface resolved as 2:10:10:10 with no exponent bias shares that layout, and the copy
/// keeps the 7e3 bits (Gears of War 3 decodes its scene's exponent and mantissa from such a
/// copy). The output keeps the values as half floats, and a 2:10:10:10 texture of it reads
/// the bits again. With a bias the copy scales the values and stores them as 2:10:10:10
/// unsigned normalized like any other surface (Forza Horizon 2 resolves its 7e3 scene with
/// -2 and -4 and reads it back with the matching texture exponent adjust +2 and +4; read as
/// 7e3 bits its exposure came out far too bright). Inferred from these two games.
///
/// `None` is a destination format this renderer does not store.
fn color_resolve_format(
    dest_format: u32,
    info: u32,
    has_float10: bool,
) -> Option<(vk::Format, bool)> {
    // R16_UNORM cannot represent negative values. Keep unsupported modes explicit.
    if dest_format == FORMAT_16 {
        let number = (info >> RESOLVE_NUMBER_SHIFT) & RESOLVE_NUMBER_MASK;
        if !matches!(
            number,
            RESOLVE_NUMBER_UNSIGNED | RESOLVE_NUMBER_UNSIGNED_INTEGER
        ) {
            return None;
        }
    }
    let float10_alias = dest_format == FORMAT_2_10_10_10 && resolve_bias(info) == 0 && has_float10;
    let format = if float10_alias {
        vk::Format::R16G16B16A16_SFLOAT
    } else {
        resolve_format(dest_format)?
    };
    Some((format, float10_alias))
}

fn resolve_clamp(dest_format: u32, number: u32, float10_alias: bool) -> Option<crate::copy::Clamp> {
    if float10_alias {
        return Some(crate::copy::Clamp::Float7e3Range);
    }
    if !matches!(dest_format, FORMAT_16 | FORMAT_16_16 | FORMAT_16_16_16_16) {
        return Some(crate::copy::Clamp::None);
    }
    match number {
        RESOLVE_NUMBER_UNSIGNED => Some(crate::copy::Clamp::Unit),
        RESOLVE_NUMBER_SIGNED => Some(crate::copy::Clamp::SignedUnit),
        RESOLVE_NUMBER_UNSIGNED_INTEGER => Some(crate::copy::Clamp::Unsigned16Integer),
        _ => None,
    }
}

impl VulkanRenderer {
    /// Find a live resolved output that should absorb `written` (`copy_end_x` wide) as a band or
    /// tile cell, skipping dead (all-stale) outputs and any candidate no newer than an active
    /// exact output at `written.base`.
    pub(super) fn resolve_band(
        &self,
        written: &Layout,
        copy_end_x: u32,
        format: vk::Format,
        width: u32,
        height: u32,
        window: (i32, i32),
        allow_whole_texture: bool,
    ) -> Option<(u32, u32, u32)> {
        let exact_version = self
            .resolved
            .get(&written.base)
            .filter(|r| {
                r.image.format == format
                    && r.image.width == width
                    && r.image.height == height
                    && !r.stale.covers(r.memory.line())
            })
            .map(|r| r.version);
        let candidates = self.resolved.values().filter_map(|r| {
            (r.image.format == format && !r.stale.covers(r.memory.line())).then_some(
                BandCandidate {
                    memory: r.memory,
                    version: r.version,
                    whole_texture: r.whole_texture,
                    full_extent: r.extent == [r.memory.pitch, r.memory.height],
                },
            )
        });
        find_band(
            candidates,
            written,
            copy_end_x,
            height,
            window,
            exact_version,
            allow_whole_texture,
        )
    }
    /// An output of this size and format is in `resolved` afterwards. A band reuses the image
    /// the resolve landed in. Otherwise a fitting image, or a parked one of this size, is kept.
    ///
    /// A new image is created like the render targets it is copied from (`COLOR_ATTACHMENT`
    /// too): Adreno compresses both alike, so the copy needs no decompression through memory
    /// the driver allocates per copy.
    pub(super) fn ensure_resolve_output(
        &mut self,
        address: u32,
        width: u32,
        height: u32,
        output_format: vk::Format,
        texel_bytes: u32,
        landed_in_band: bool,
        is_depth: bool,
    ) -> Result<(), String> {
        let fits = landed_in_band
            || self.resolved.get(&address).is_some_and(|r| {
                r.image.width == width
                    && r.image.height == height
                    && r.image.format == output_format
            });
        if fits || self.unpark(address, output_format, width, height) {
            return Ok(());
        }
        self.park(address);
        let image = if is_depth {
            self.context.image(
                width,
                height,
                output_format,
                crate::depth_color::NUMERIC_RESOLVE_USAGE,
                vk::ImageAspectFlags::COLOR,
            )
        } else {
            self.context.output_image(
                width,
                height,
                output_format,
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::COLOR_ATTACHMENT,
            )
        }
        .map_err(|e| e.to_string())?;
        self.outputs_made[usize::from(is_depth)] += 1;
        self.clear_new_image(image.image);
        self.resolved_writes += 1;
        let memory = Layout {
            base: address,
            pitch: width,
            height,
            texel_bytes,
        };
        self.note_resolve_range(memory.bytes());
        // A resolve output appeared or went (`resolved_generation`)
        self.resolved_generation += 1;
        self.resolved.insert(
            address,
            Resolved::new(
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                self.resolved_writes,
                memory,
            ),
        );
        self.resolve_ranges_counts = Some((self.resolved.len(), self.parked.len()));
        Ok(())
    }

    /// Copies the colour surface into the output. A 4× surface drawn at its samples (`wide_twin`:
    /// the wide image, 2×2 pixels a pixel of the surface) is read from that image, each pixel
    /// from its samples as RB_COPY_CONTROL COPY_SAMPLE_SELECT (bits 4-6) asks. Alone in the
    /// Dark's tutorial controller is drawn 4× and resolved as the mean of its samples. Any other
    /// surface is `vkCmdCopyImage` when that writes the same texels, and a draw otherwise.
    fn copy_color_resolve(
        &mut self,
        bus: &mut dyn GpuBus,
        copy: ColorResolveCopy,
    ) -> Result<(), String> {
        let ColorResolveCopy {
            target,
            control,
            address,
            area,
            delta,
            scale,
            clamp,
            source_rect,
            source_y,
        } = copy;
        let (drawn, sample_scale) = self.wide_twin(bus, target, true);
        // The resolve's parts apart in the pass timing (FREY_PASS_TIMING)
        self.mark(|| "resolve: copy".to_string());
        let source_rows = source_y.saturating_add(area.extent.height);
        if sample_scale == 2 {
            let gather = crate::copy::Gather::from_sample_select((control >> 4) & 7);
            if !matches!(gather, crate::copy::Gather::All) {
                self.ignored_note(&format!(
                    "4x MSAA resolve of {gather:?}: {}",
                    crate::copy::SAMPLE_PLACES
                ));
            }
            let wide_rows = source_rows.saturating_mul(2);
            self.target_rows(drawn, wide_rows)?;
            // What another image holds of the source's tiles comes into it first
            self.claim_colour_read(drawn, scaled_rect(source_rect, 2))?;
            self.transition_rows(drawn, wide_rows, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
            let source = self.targets[&drawn].image.view;
            self.copy_by_drawing(DrawnCopy {
                source,
                address,
                layer: None,
                area,
                delta,
                scale,
                gather,
                clamp,
            })?;
        } else {
            self.target_rows(target, source_rows)?;
            // What another image holds of the source's tiles comes into it first
            self.claim_colour_read(target, source_rect)?;
            if clamp != crate::copy::Clamp::None
                || !self.transfer_copy(target, address, area, delta, scale)?
            {
                let source = if is_multisampled(target.samples) {
                    self.resolve_msaa_color(target, source_rect)?
                } else {
                    self.transition_rows(
                        target,
                        source_rows,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    )?;
                    self.targets[&target].image.view
                };
                self.copy_by_drawing(DrawnCopy {
                    source,
                    address,
                    layer: None,
                    area,
                    delta,
                    scale,
                    gather: crate::copy::Gather::Texel,
                    clamp,
                })?;
            }
        }
        Ok(())
    }

    /// Records how the output is read, and retargets its memory when the same image is written
    /// in another destination format of its size (an 8:8:8:8 and a 2:10:10:10 output alike are
    /// R8G8B8A8). A band keeps the image's existing memory.
    fn note_resolve_reading(
        &mut self,
        address: u32,
        texel_bytes: u32,
        float10_alias: bool,
        swapped: bool,
        own_image: bool,
    ) {
        let format_change = self.resolved.get_mut(&address).and_then(|resolved| {
            resolved.float10_alias = float10_alias;
            resolved.swapped = swapped;
            (own_image && resolved.memory.texel_bytes != texel_bytes).then(|| {
                let old_end = resolved.memory.bytes().1;
                let new_memory = Layout {
                    texel_bytes,
                    ..resolved.memory
                };
                (old_end, new_memory)
            })
        });
        if let Some((old_end, new_memory)) = format_change {
            let new_bytes = new_memory.bytes();
            if new_bytes.1 > old_end {
                self.note_resolve_range(new_bytes);
            }
            self.resolved.get_mut(&address).expect("checked").memory = new_memory;
            if new_bytes.1 < old_end {
                self.resolve_ranges_dirty = true;
            }
            self.resolved_generation += 1;
        }
    }

    /// Keep the image resident until a consumer actually needs guest bytes.
    pub(super) fn publish_resolve_rect(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        info: u32,
        area: vk::Rect2D,
        written: impl Into<Ranges>,
    ) {
        let mut written = written.into();
        let Some((_, end)) = written.iter().last() else {
            return;
        };
        self.note_resolve_memory(bus, address, end);
        let resolved = self.resolved.get_mut(&address).expect("resolved");
        resolved.writeback = Some(ResolveWriteback {
            area,
            info,
            guest_bytes: resolved.memory.texel_bytes,
        });
        let limit = address + resolved.watched_bytes;
        if end > limit {
            written.remove((limit, end));
        }
        if debug().trace_readback {
            resolved.publication = Some(writeback::Publication::new(
                resolved.version,
                self.submissions,
            ));
        }
        // Protection is page-granular, but an eventual RAM store owns only
        // the texels actually written. Never fill holes between rows or tiles.
        for (start, end) in writeback::covered_pages(&written) {
            let discarded = bus.protect_gpu_read(start, end - start);
            if !discarded.is_empty() {
                self.discard_recycled_pages(&discarded);
            }
        }
        // Sampling can invalidate entire rows, but a different view of those
        // rows still owns every byte outside the new rectangle. Give each
        // byte a single owner, independent of which view gets read back first.
        let others = self
            .resolved
            .iter_mut()
            .filter(|(&base, _)| base != address)
            .map(|(_, r)| r)
            .chain(self.parked.values_mut());
        for other in others {
            other.pending_readback.subtract(&written);
        }
        self.resolved
            .get_mut(&address)
            .expect("resolved")
            .pending_readback
            .union(written);
    }

    /// An output this address falls inside, of the same pitch and texel size, when the resolve
    /// was not placed as a band of it. Those bytes become this resolve's own image and go stale
    /// in the output they overlapped.
    fn resolve_overlapped_output(
        &self,
        address: u32,
        pitch: u32,
        texel_bytes: u32,
    ) -> Option<(u32, u32, u32, vk::Format)> {
        self.resolved.iter().find_map(|(&base, resolved)| {
            let bytes = resolved.memory.bytes();
            (address > base
                && address < bytes.1
                && resolved.memory.pitch == pitch
                && resolved.memory.texel_bytes == texel_bytes)
                .then_some((
                    base,
                    resolved.image.width,
                    resolved.image.height,
                    resolved.image.format,
                ))
        })
    }

    /// EDRAM → memory copy and clears (RB_MODECONTROL = 6).
    pub(super) fn resolve(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
        self.publish_exports(bus)?;
        if debug().frame_draws == Some(self.frames) {
            let r = bus.registers();
            eprintln!(
                "frame resolve control {:08X} dest {:08X} info {:08X} surface {:08X} color {:08X} window {:08X}",
                r.get(reg::RB_COPY_CONTROL),
                r.get(reg::RB_COPY_DEST_BASE),
                r.get(reg::RB_COPY_DEST_INFO),
                r.get(reg::RB_SURFACE_INFO),
                r.get(reg::RB_COLOR_INFO),
                r.get(reg::PA_SC_WINDOW_OFFSET),
            );
        }
        let control = bus.registers().get(reg::RB_COPY_CONTROL);
        let source = control & 7;
        // Clears below go to render target 0 when depth is the copy source
        let color_source = if source < MAX_TARGETS as u32 {
            source as usize
        } else {
            0
        };
        let target_key = self.color_target_at(bus, color_source)?;
        // Debugging (env FREY_LOG_FRAME_DRAWS=<frame>): the image a resolve of that frame reads
        if debug().frame_draws == Some(self.frames) {
            let size = self
                .targets
                .get(&target_key)
                .map(|t| (t.image.width, t.image.height, t.drawn_height));
            eprintln!(
                "frame resolve source: {:03X}/{}/{}x{} {size:?}",
                target_key.base, target_key.pitch, target_key.format, target_key.samples
            );
        }
        // gpu-005 Xe_ResolveInto submits a RECTLIST with a float2 vertex buffer. D3D also
        // submits several such rectangles in every tiled pass; the scissor alone is not the
        // copy area. Reading through the bus records these changing vertices for replays.
        let bounds = crate::resolve_rect::rectangle(bus, draw, |bus, address, bytes| {
            self.settle_exports_in(bus, (address, address.wrapping_add(bytes)))?;
            self.prepare_ram_access(bus, address, bytes)
        })?;
        let r = bus.registers();
        let (copy_rect, crop) = clipped_resolve_rect(
            bounds,
            [
                r.get(reg::PA_SC_WINDOW_SCISSOR_TL),
                r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
            ],
            r.get(reg::PA_SC_WINDOW_OFFSET),
            r.get(reg::PA_SU_SC_MODE_CNTL),
            target_key.pitch,
        );
        if copy_rect.extent.width == 0 || copy_rect.extent.height == 0 {
            // Nothing to copy: named in the report with where it would have gone
            let r = bus.registers();
            let note = format!(
                "resolve with an empty rectangle skipped: dest {:08X} pitch {:08X} info {:08X} bounds {bounds:?}",
                r.get(reg::RB_COPY_DEST_BASE),
                r.get(reg::RB_COPY_DEST_PITCH),
                r.get(reg::RB_COPY_DEST_INFO)
            );
            self.ignored_note(&note);
            return Ok(());
        }
        let dest_base = bus.registers().get(reg::RB_COPY_DEST_BASE) & !0xFFF;
        let pitch_register = bus.registers().get(reg::RB_COPY_DEST_PITCH);
        let (dest_width, dest_height) = (pitch_register & 0x3FFF, (pitch_register >> 16) & 0x3FFF);
        let info = bus.registers().get(reg::RB_COPY_DEST_INFO);
        let dest_format = (info >> 7) & 0x3F;
        let clear_color = control & (1 << 8) != 0;
        let copy = control & (1 << 20) != 0;
        let will_copy_color = copy
            && source != COPY_SOURCE_DEPTH
            && dest_base != 0
            && dest_width > 0
            && dest_height > 0;
        if source == COPY_SOURCE_DEPTH || will_copy_color {
            self.end_pass(PassEnd::Resolve);
            if source == COPY_SOURCE_DEPTH {
                self.resolve_depth(bus, copy_rect, crop)?;
            }
        }
        if debug().log_resolves && self.log.len() < 4000 {
            let mut r = |register: u32| bus.registers().get(register);
            self.log.push(format!(
                "resolve after draw {} control {control:08X} dest {dest_base:08X} {dest_width}x{dest_height} fmt {dest_format} info {info:08X} \
                 dest_offset {:08X} window_offset {:08X} scissor {:08X}-{:08X} color_info {:08X} surface {:08X} mode_cntl {:08X} clear {:08X} depth_clear {:08X} depth_info {:08X}",
                self.draws,
                r(reg::RB_COPY_DEST_OFFSET),
                r(reg::PA_SC_WINDOW_OFFSET),
                r(reg::PA_SC_WINDOW_SCISSOR_TL),
                r(reg::PA_SC_WINDOW_SCISSOR_BR),
                r(reg::RB_COLOR_INFO),
                r(reg::RB_SURFACE_INFO),
                r(reg::PA_SU_SC_MODE_CNTL),
                r(reg::RB_COLOR_CLEAR),
                r(reg::RB_DEPTH_CLEAR),
                r(reg::RB_DEPTH_INFO),
            ));
        }
        if will_copy_color {
            let has_float10 = self.targets.get(&target_key).is_some_and(|t| t.has_float10);
            let Some((output_format, float10_alias)) =
                color_resolve_format(dest_format, info, has_float10)
            else {
                let number = (info >> RESOLVE_NUMBER_SHIFT) & RESOLVE_NUMBER_MASK;
                return Err(format!("resolve format {dest_format} (number {number})"));
            };
            let (address, crop) = destination_past_edge(
                frey_gpu::bus::physical_address(dest_base),
                [dest_width, dest_height],
                crop,
                resolve_texel_bytes(dest_format),
            );
            let source_x = copy_rect.offset.x as u32;
            let source_y = copy_rect.offset.y as u32;
            let Some(ColorResolveSpan {
                width,
                height,
                copy_width,
                copy_height,
            }) = color_resolve_span(dest_width, dest_height, crop, copy_rect.extent)
            else {
                return Err("resolve rectangle outside its destination".into());
            };
            // A tile of a larger image resolved earlier (same width): its base is 4 KiB aligned,
            // so it starts at a whole 32×32 tile of the destination's tiled layout
            // (`tiling::tiled_offset_32`: tile rows of width / 32 tiles, 1024 words each)
            // Texels of 8 bytes (16:16:16:16 float) make 8 KiB tiles: Fable II's loading
            // screen resolves its lower band 1280 × 512 × 8 bytes after the upper one.
            // The size in memory, not the image's: Fable II's second 256×256 1:5:5:5 terrain
            // map follows the first 128 KiB on and was taken for a band of it (black ground)
            let texel_bytes = resolve_texel_bytes(dest_format);
            // The memory this resolve writes: rows up to the copy's end of its destination
            let written = Layout {
                base: address,
                pitch: dest_width,
                height: crop[1] + copy_height,
                texel_bytes,
            };
            // A band can clip the copy further once its output is known.
            // Before replacing any image the requested rectangle bounds it.
            let tiled = info & (1 << 3) == 0;
            if !self.exports_pending.is_empty() || !self.exports_ready.is_empty() {
                // Subword endian swaps can reach any byte of the last dword.
                let end = written
                    .copied_watch_end(crop, [copy_width, copy_height], tiled)
                    .next_multiple_of(4);
                self.settle_exports_in(bus, (written.base, end))?;
            }
            // A band of a live output (`Layout::place`), or a tile cell in a whole texture
            // (`Layout::place_tiles`). Ignores completely stale outputs and any candidate older
            // than an existing live output at `address` of this format and size.
            let resolve_window = window_offset(bus.registers().get(reg::PA_SC_WINDOW_OFFSET));
            let band = self.resolve_band(
                &written,
                crop[0] + copy_width,
                output_format,
                width,
                height,
                resolve_window,
                true,
            );
            // In the app's log, first cases: a resolve starting inside an output of its layout
            // that is no band of it
            if band.is_none() {
                if let Some((base, image_width, image_height, image_format)) =
                    self.resolve_overlapped_output(address, dest_width, texel_bytes)
                {
                    static SEEN: std::sync::Mutex<Vec<(u32, u32)>> =
                        std::sync::Mutex::new(Vec::new());
                    let frames = self.frames;
                    note_resolve_once(&SEEN, (address, base), || {
                        format!(
                            "frame {frames}: resolve {address:08X} copy {copy_width}x{copy_height} (crop {crop:?}) starts inside the output {base:08X} ({image_width}x{image_height} {image_format:?}) {} bytes on, not as a band of it: its own image, those bytes stale there",
                            address - base
                        )
                    });
                }
            }
            if debug().log_resolves && self.log.len() < 4000 {
                self.log.push(format!(
                    "  tile {band:X?} source ({source_x},{source_y}) copy {copy_width}x{copy_height}"
                ));
            }
            // In the app's log (first cases of each pair): a resolve written into an older output
            // as one of its bands, the place the picture lands decided by what earlier scenes
            // left behind
            if let Some((base, band_x, band_y)) = band {
                static SEEN: std::sync::Mutex<Vec<(u32, u32)>> = std::sync::Mutex::new(Vec::new());
                let frames = self.frames;
                note_resolve_once(&SEEN, (address, base), || {
                    let (old_width, old_height) = self
                        .resolved
                        .get(&base)
                        .map_or((0, 0), |r| (r.image.width, r.image.height));
                    format!(
                        "frame {frames}: resolve {address:08X} {width}x{height} written as the band at ({band_x},{band_y}) of the output {base:08X} ({old_width}x{old_height})"
                    )
                });
            }
            let (address, dest_x, dest_y) = band.unwrap_or((address, 0, 0));
            let (dest_x, dest_y) = (dest_x + crop[0], dest_y + crop[1]);
            // Debugging (env FREY_LOG_FRAME_DRAWS=<frame>): where each resolve of that frame lands
            if debug().frame_draws == Some(self.frames) {
                let r = bus.registers();
                eprintln!(
                    "frame resolve placed: dest {dest_base:08X} {dest_width}x{dest_height} fmt {dest_format} into {address:08X} at ({dest_x},{dest_y}) copy {copy_width}x{copy_height} from ({source_x},{source_y}) rectangle {bounds:?} crop {crop:?} band {band:X?} dest_offset {:08X} window {:08X} scissor {:08X}-{:08X} mode_cntl {:08X}",
                    r.get(reg::RB_COPY_DEST_OFFSET),
                    r.get(reg::PA_SC_WINDOW_OFFSET),
                    r.get(reg::PA_SC_WINDOW_SCISSOR_TL),
                    r.get(reg::PA_SC_WINDOW_SCISSOR_BR),
                    r.get(reg::PA_SU_SC_MODE_CNTL),
                );
            }
            self.drain_overlapping_writebacks(
                bus,
                address,
                width.saturating_mul(height).saturating_mul(texel_bytes),
            );
            // A colour output only: a depth resolve (R32F, not drawable) at the same place is
            // made again (copies draw into it: `copy`)
            self.ensure_resolve_output(
                address,
                width,
                height,
                output_format,
                texel_bytes,
                band.is_some(),
                false,
            )?;
            self.prepare_resolve_write(bus, address, info, false)?;
            self.note_resolve_reading(
                address,
                texel_bytes,
                float10_alias,
                info & RESOLVE_SWAP_RED_BLUE != 0,
                band.is_none(),
            );
            let (image_width, image_height) = {
                let resolved = &self.resolved[&address];
                (resolved.image.width, resolved.image.height)
            };
            let Some(area) = resolve_output_rect(
                dest_x,
                dest_y,
                copy_width,
                copy_height,
                image_width,
                image_height,
            ) else {
                return Err("resolve rectangle outside its output image".into());
            };
            if let Some(resolved) = self.resolved.get_mut(&address) {
                resolved.extent = [
                    resolved.extent[0].max(dest_x + area.extent.width),
                    resolved.extent[1].max(dest_y + area.extent.height),
                ];
            }
            let delta = [
                source_x as i32 - dest_x as i32,
                source_y as i32 - dest_y as i32,
            ];
            let scale = resolve_scale(info);
            let number = (info >> RESOLVE_NUMBER_SHIFT) & RESOLVE_NUMBER_MASK;
            let clamp = resolve_clamp(dest_format, number, float10_alias).unwrap_or_else(|| {
                self.ignored_note(&format!(
                    "resolve into fixed-point format {dest_format} with number format {number}: stored unclamped"
                ));
                crate::copy::Clamp::None
            });
            self.copy_color_resolve(
                bus,
                ColorResolveCopy {
                    target: target_key,
                    control,
                    address,
                    area,
                    delta,
                    scale,
                    clamp,
                    source_rect: copy_rect,
                    source_y,
                },
            )?;
            self.resolves += 1;
            let ranges = written.copied_ranges(
                crop,
                [area.extent.width, area.extent.height],
                tiled,
                info & 3,
            );
            self.publish_resolve_rect(bus, address, info, area, ranges);
        }
        self.mark(|| "resolve: done, until the next pass".to_string());
        // Copy and clear rasterize the same rectangle. In particular a copy clipped away
        // by the current band's scissor must not clear its EDRAM either.
        let clear_depth = control & COPY_CONTROL_DEPTH_CLEAR != 0;
        if !clear_color && !clear_depth {
            return Ok(());
        }
        let rect = copy_rect;
        if rect.extent.width == 0 || rect.extent.height == 0 {
            return Ok(());
        }
        self.clear_rect(bus, target_key, rect, clear_color, clear_depth)?;
        Ok(())
    }
    /// Commits finished occlusion query counts and resolve write-backs into guest memory.
    pub(super) fn write_back(&mut self, bus: &mut dyn GpuBus) {
        // ZPASS_DONE counts: each entry two little-endian words, the count in the first
        // (the command processor's layout, `SAMPLE_COUNT_ENTRIES`)
        static DELAY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let delay = *DELAY.get_or_init(|| {
            std::env::var("FREY_SAMPLE_DELAY")
                .ok()
                .and_then(|t| t.parse().ok())
                .unwrap_or(0)
        });
        let frames = self.frames;
        self.delayed_samples.extend(
            std::mem::take(&mut self.sample_writes)
                .into_iter()
                .map(|(a, c, f)| (frames, a, c, f)),
        );
        let previous = occlusion_results() == OcclusionResults::Previous;
        while self
            .delayed_samples
            .front()
            .is_some_and(|&(frame, _, _, _)| frame + delay <= frames)
        {
            let (_, address, count, fail) = self.delayed_samples.pop_front().expect("checked");
            if previous {
                // Answered at the event already: kept for the address's next query
                self.previous_samples.insert(address, (count, fail));
                continue;
            }
            if let Some(event_frame) = self.sample_event_frames.get(&address) {
                let late = self.frames.saturating_sub(*event_frame).min(3) as usize;
                self.sample_lateness[late] += 1;
            }
            write_sample_counters(bus, address, count, fail);
        }
        self.write_back_resolves(bus);
    }
    /// Debugging (env FREY_DUMP_RESOLVES_RAW=<dir>, with `resolved_images`): every resolve
    /// output's and packed depth companion's texels as stored, for exact comparisons of two
    /// builds (the PNG dumps round float texels to 8 bits)
    pub(super) fn dump_resolves_raw(&mut self, directory: &str, addresses: &[u32]) {
        if self.finish().is_err() {
            return;
        }
        let _ = std::fs::create_dir_all(directory);
        for &address in addresses {
            for (kind, images) in [("output", &self.resolved), ("packed", &self.packed_depth)] {
                let Some(resolved) = images.get(&address) else {
                    continue;
                };
                let image = &resolved.image;
                let Ok(texels) = self.context.read_image(image, resolved.layout) else {
                    continue;
                };
                let path = format!(
                    "{directory}/{kind}-{address:08x}-{}x{}-{}.raw",
                    image.width,
                    image.height,
                    image.format.as_raw()
                );
                let _ = std::fs::write(path, texels);
            }
        }
    }
    /// A resolve's output as RGBA8 (debug captures only: waits for the GPU).
    pub(super) fn read_resolved(&mut self, address: u32) -> Option<(u32, u32, Vec<u8>)> {
        self.finish().ok()?;
        let resolved = self.resolved.get_mut(&address)?;
        let layout = resolved.layout;
        let image = &resolved.image;
        let (width, height, format) = (image.width, image.height, image.format);
        let pixels = self.context.read_image(image, layout).ok()?;
        Some((width, height, dump_rgba8(format, pixels)))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        color_resolve_format, color_resolve_span, destination_past_edge, note_resolve_once,
        resolve_clamp, resolve_output_rect,
    };
    use crate::copy::Clamp;
    use crate::xenos_formats::{
        resolve_texel_bytes, FORMAT_16, FORMAT_16_16, FORMAT_16_16_16_16, FORMAT_2_10_10_10,
        RESOLVE_NUMBER_SHIFT, RESOLVE_NUMBER_SIGNED, RESOLVE_NUMBER_UNSIGNED,
        RESOLVE_NUMBER_UNSIGNED_INTEGER, TARGET_HEIGHT,
    };
    use ash::vk;

    #[test]
    fn single_channel_fixed_resolves_use_two_bytes_and_unsigned_values() {
        assert_eq!(resolve_texel_bytes(FORMAT_16), 2);
        let output = Some((vk::Format::R16_UNORM, false));
        assert_eq!(color_resolve_format(FORMAT_16, 0, false), output);
        let integer = RESOLVE_NUMBER_UNSIGNED_INTEGER << RESOLVE_NUMBER_SHIFT;
        assert_eq!(color_resolve_format(FORMAT_16, integer, false), output);
        assert_eq!(
            resolve_clamp(FORMAT_16, RESOLVE_NUMBER_UNSIGNED_INTEGER, false),
            Some(Clamp::Unsigned16Integer)
        );
        let signed = RESOLVE_NUMBER_SIGNED << RESOLVE_NUMBER_SHIFT;
        assert_eq!(color_resolve_format(FORMAT_16, signed, false), None);
    }

    #[test]
    fn a_resolve_note_is_kept_once_per_pair_and_stops_at_64() {
        let seen = std::sync::Mutex::new(Vec::new());
        note_resolve_once(&seen, (1, 2), || "first".to_string());
        note_resolve_once(&seen, (1, 2), || panic!("printed again"));
        for n in 0..70 {
            note_resolve_once(&seen, (n, n + 1), || String::new());
        }
        assert_eq!(seen.lock().unwrap().len(), 64);
    }

    #[test]
    fn a_copy_keeps_the_part_that_lands_inside_its_destination() {
        let span = color_resolve_span(
            1280,
            720,
            [100, 200],
            vk::Extent2D {
                width: 2000,
                height: 2000,
            },
        )
        .unwrap();
        assert_eq!(span.width, 1280);
        assert_eq!(span.height, 720);
        assert_eq!(span.copy_width, 1180);
        assert_eq!(span.copy_height, 520);
    }

    #[test]
    fn destination_height_stops_at_the_render_target_limit() {
        let span = color_resolve_span(
            64,
            3000,
            [0, 0],
            vk::Extent2D {
                width: 64,
                height: 3000,
            },
        )
        .unwrap();
        assert_eq!(span.height, TARGET_HEIGHT);
        assert_eq!(span.copy_height, TARGET_HEIGHT);
    }

    #[test]
    fn a_band_near_the_image_edge_is_cut_to_the_texels_that_remain() {
        let area = resolve_output_rect(90, 10, 30, 40, 100, 80).unwrap();
        assert_eq!(area.offset.x, 90);
        assert_eq!(area.offset.y, 10);
        assert_eq!(area.extent.width, 10);
        assert_eq!(area.extent.height, 40);
    }

    #[test]
    fn a_copy_that_starts_past_the_image_is_not_written() {
        assert!(resolve_output_rect(100, 0, 16, 16, 100, 50).is_none());
    }

    #[test]
    fn cube_faces_drawn_side_by_side_land_a_whole_face_apart() {
        for face in 0..6 {
            let (address, crop) =
                destination_past_edge(0x12FC_5000 + 0x2000 * face, [64, 64], [64 * face, 0], 4);
            assert_eq!(address, 0x12FC_5000 + 0x4000 * face);
            assert_eq!(crop, [0, 0]);
        }
    }

    #[test]
    fn a_destination_moves_as_the_tiled_address_does() {
        use frey_gpu::tiling::tiled_offset;
        for (bytes, crop) in [(4, [64, 0]), (4, [130, 70]), (8, [96, 64]), (2, [128, 0])] {
            let (address, left) = destination_past_edge(0, [64, 64], crop, bytes);
            assert_eq!(
                address + tiled_offset(left[0], left[1], 64, bytes) * bytes,
                tiled_offset(crop[0], crop[1], 64, bytes) * bytes
            );
        }
        // Inside the destination nothing moves
        assert_eq!(
            destination_past_edge(0x1000, [64, 64], [32, 32], 4),
            (0x1000, [32, 32])
        );
    }

    #[test]
    fn a_rectangle_past_the_destination_is_not_copied() {
        assert!(color_resolve_span(
            1280,
            720,
            [1280, 0],
            vk::Extent2D {
                width: 16,
                height: 16,
            },
        )
        .is_none());
    }

    #[test]
    fn a_7e3_surface_resolved_as_2_10_10_10_without_bias_keeps_half_floats() {
        assert_eq!(
            color_resolve_format(FORMAT_2_10_10_10, 0, true),
            Some((vk::Format::R16G16B16A16_SFLOAT, true))
        );
    }

    #[test]
    fn a_biased_or_ordinary_2_10_10_10_resolve_stores_normalized_bits() {
        let biased = 1 << 16;
        assert_eq!(
            color_resolve_format(FORMAT_2_10_10_10, biased, true),
            Some((vk::Format::A2B10G10R10_UNORM_PACK32, false))
        );
        assert_eq!(
            color_resolve_format(FORMAT_2_10_10_10, 0, false),
            Some((vk::Format::A2B10G10R10_UNORM_PACK32, false))
        );
    }

    #[test]
    fn an_unknown_resolve_format_is_not_stored() {
        assert_eq!(color_resolve_format(0, 0, false), None);
    }

    #[test]
    fn a_7e3_alias_keeps_the_surface_range() {
        assert_eq!(
            resolve_clamp(FORMAT_16_16, RESOLVE_NUMBER_SIGNED, true),
            Some(Clamp::Float7e3Range)
        );
    }

    #[test]
    fn a_colour_that_is_not_16_bit_fixed_is_stored_as_it_is() {
        assert_eq!(
            resolve_clamp(FORMAT_2_10_10_10, RESOLVE_NUMBER_SIGNED, false),
            Some(Clamp::None)
        );
    }

    #[test]
    fn unsigned_and_signed_16_bit_fixed_clamp_to_their_ranges() {
        assert_eq!(
            resolve_clamp(FORMAT_16_16, RESOLVE_NUMBER_UNSIGNED, false),
            Some(Clamp::Unit)
        );
        assert_eq!(
            resolve_clamp(FORMAT_16_16_16_16, RESOLVE_NUMBER_SIGNED, false),
            Some(Clamp::SignedUnit)
        );
    }

    #[test]
    fn an_integer_number_format_stores_unsigned_16_bit_integers() {
        assert_eq!(
            resolve_clamp(FORMAT_16_16_16_16, RESOLVE_NUMBER_UNSIGNED_INTEGER, false),
            Some(Clamp::Unsigned16Integer)
        );
    }

    #[test]
    fn an_unknown_number_format_is_left_unclamped_by_the_caller() {
        assert_eq!(resolve_clamp(FORMAT_16_16, 3, false), None);
    }
}
