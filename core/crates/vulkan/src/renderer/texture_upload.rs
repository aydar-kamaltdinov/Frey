// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Textures read from guest memory: uploads, stacked and volume layouts, native formats.

use super::*;
use crate::frame_costs::now_nanos;
use crate::texture_cpu::texels::{
    r8_texels, swizzle_rgba8, typed_cube_16, typed_face_texels, untile_volume,
};
use crate::texture_decode::{Output, TextureDecoder};
use std::borrow::Cow;

mod cache;
mod native_bc;
mod shared;

use crate::submission_slot::DmaUpload;

enum ImageRead {
    /// The entire read lands at `offset`. A packed image starts inside it.
    Linear {
        read: Box<dyn frey_gpu::bus::PendingRead>,
        offset: u64,
    },
    Compute(DmaUpload),
}

enum TypedSource<'a> {
    Texels(&'a [u8]),
    Rows {
        offset: u64,
        pitch: u32,
        read: Option<ImageRead>,
    },
    BiasedDxt(&'a [u8]),
}

/// Size, faces, and which decode a guest fetch uses (`layout_guest_texture`).
#[derive(Clone, Copy)]
struct GuestLayout {
    block: u32,
    element: u32,
    width: u32,
    height: u32,
    pitch: u32,
    pitch_blocks: u32,
    /// Packed base corner, in source blocks (texels for uncompressed images).
    tail: (u32, u32),
    blocks_x: u32,
    blocks_y: u32,
    cube: bool,
    faces: u32,
    face_stride: u32,
    bytes: u32,
    sign: u32,
    swizzle: u32,
    native_format: Option<vk::Format>,
    sign_conv: Option<([u32; 4], bool)>,
    mips: TextureMips,
}

/// An image already cached for these pages, or the upload that has to replace it.
enum GuestTexture {
    Cached((SampledView, TextureMemoKind)),
    Upload(GuestUpload),
}

/// The discriminants index the upload counters in the renderer report.
#[derive(Clone, Copy, PartialEq, Eq)]
enum UploadReason {
    Missing = 0,
    SizeChanged = 1,
    MemoryWritten = 2,
}

#[derive(Clone, Copy)]
struct GuestUpload {
    key: crate::texture_cache_log::Key,
    reason: UploadReason,
}

impl GuestUpload {
    fn needs_image(self) -> bool {
        self.reason != UploadReason::MemoryWritten
    }
}

/// Shared fetch, layout, and cache state passed through the guest-texture upload paths.
#[derive(Clone, Copy)]
struct GuestContext<'a> {
    address: u32,
    words: &'a [u32; 6],
    fetch: &'a FetchConstant,
    layout: GuestLayout,
    upload: GuestUpload,
}

impl GuestContext<'_> {
    fn linear_offset(&self) -> u64 {
        let l = self.layout;
        u64::from(l.tail.1 * l.pitch_blocks + l.tail.0) * u64::from(l.element)
    }

    /// A single plane whose rows Vulkan can copy without decoding the texels.
    /// RGBA8 byte order can be expressed by the image view before sampling.
    fn linear_format(&self) -> Option<(vk::Format, bool)> {
        let layout = self.layout;
        if self.fetch.tiled || layout.faces != 1 || layout.sign_conv.is_some() {
            return None;
        }
        if layout.element == 1 {
            return Some((vk::Format::R8_UNORM, true));
        }
        match self.fetch.format {
            FORMAT_8_8_8_8 => {
                // sRGB conversion happens before the view swizzle. Alpha must
                // stay linear. Packed tails may start partway through a row.
                if layout.sign & GAMMA_RGB_MASK == GAMMA_RGB
                    || layout.mips.packed_base
                    || env_once!("FREY_CHECK_MIPS").is_some()
                {
                    return None;
                }
                Some((vk::Format::R8G8B8A8_UNORM, false))
            }
            FORMAT_24_8_FLOAT | FORMAT_32_32_32_FLOAT => None,
            format if self.fetch.endian == 0 => {
                typed_texels(format).map(|(_, format, replicate)| (format, replicate))
            }
            _ => None,
        }
    }

    fn cpu_level(&self) -> crate::texture_cpu::Level {
        let GuestLayout {
            pitch_blocks,
            tail,
            element,
            block,
            width,
            height,
            blocks_x,
            blocks_y,
            ..
        } = self.layout;
        crate::texture_cpu::Level {
            tiled: self.fetch.tiled,
            format: self.fetch.format,
            tail,
            pitch_blocks,
            element,
            block,
            width,
            height,
            blocks_x,
            blocks_y,
        }
    }
}

impl VulkanRenderer {
    /// `FREY_DUMP_TEXTURES` is `<dir>[,<hex address>]`. The file is written in that directory.
    fn dump_texture_file(&self, spec: &str, name: String, bytes: Vec<u8>) {
        let directory = spec.split(',').next().unwrap_or(spec);
        let path = format!("{directory}/{name}");
        if let Some(parent) = std::path::Path::new(&path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(path, bytes);
    }

    /// An upload records copies and barriers, so it ends the open pass unless its image can be
    /// written in the early command buffer.
    fn begin_texture_upload(&mut self, early: bool) {
        if early {
            self.early_uploads += 1;
        } else {
            self.end_pass(PassEnd::TextureUpload);
        }
    }

    /// Retires any existing cached image at `key`, creates and inserts the replacement image,
    /// records its watched range, and logs the cache update. The image is empty until
    /// `commit_texture_upload`.
    fn replace_cached_texture<E: std::fmt::Display>(
        &mut self,
        key: crate::texture_cache_log::Key,
        bytes: u32,
        content: Option<u64>,
        create: impl FnOnce(&Context) -> Result<Image, E>,
    ) -> Result<(), String> {
        let replaced = self.textures.remove(&key).map(|old| {
            // Only retiring an image invalidates cached views. A first upload
            // for a different key leaves every existing view usable.
            self.texture_generation += 1;
            let bytes = old.bytes;
            self.discard_image(old.image);
            bytes
        });
        let began = now_nanos();
        let image = create(&self.context);
        self.frame_costs.uploads.image += now_nanos() - began;
        let image = image.map_err(|e| e.to_string())?;
        self.record_cached_texture_range(key.0, bytes);
        self.textures.insert(
            key,
            Texture {
                image,
                bytes,
                volume_rows: None,
                version: None,
                mips: None,
                sparse_base: None,
                sparse_mips: None,
                volatility: TextureVolatility::default(),
            },
        );
        self.texture_cache_log.put(
            key,
            bytes,
            replaced.map(|old| (crate::texture_cache_log::Replaced::Changed, old)),
            content,
        );
        Ok(())
    }

    /// Transitions the cached image at `key`, copies `regions` from the upload buffer, and
    /// either generates its mip chain or returns it to shader reads. Only now does the texture
    /// count as made from its memory: until here the upload buffer may have been full and the
    /// draw prepared again.
    fn commit_texture_upload(
        &mut self,
        key: &crate::texture_cache_log::Key,
        fresh: bool,
        early: bool,
        regions: Vec<vk::BufferImageCopy>,
        generate_mips: bool,
        read: Option<ImageRead>,
    ) -> SampledView {
        let began = now_nanos();
        let texture = self.textures.get_mut(key).expect("cached texture");
        texture.version = self.watched_version;
        // A successful linear DMA does not mean the CPU stopped rewriting the source.
        texture
            .volatility
            .copied(matches!(read, Some(ImageRead::Compute(_))) && texture.version.is_some());
        let (buffer, image, aspect, view) = (
            self.slot.upload.handle(),
            texture.image.image,
            texture.image.aspect,
            SampledView::of(&texture.image),
        );
        let chain = (generate_mips && texture.image.levels > 1)
            .then(|| crate::context::MipChain::of(&texture.image));
        let initial_layout = if fresh {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        self.note_texture_written(key);
        // SAFETY: the submission owns either the upload slot or a guest read guard.
        let upload = move |device: &ash::Device,
                           command: vk::CommandBuffer,
                           buffer,
                           regions: Vec<vk::BufferImageCopy>| unsafe {
            image_barrier(
                device,
                command,
                image,
                aspect,
                initial_layout,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            device.cmd_copy_buffer_to_image(
                command,
                buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
            if let Some(chain) = chain {
                crate::context::generate_mips_of(device, command, chain);
            } else {
                image_barrier(
                    device,
                    command,
                    image,
                    aspect,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            }
        };
        if let Some(read) = read {
            debug_assert!(early);
            let shared = self.guest_ram.as_ref().unwrap().0.buffer();
            let address = u64::from(key.0);
            let (read, offset, decode) = match read {
                ImageRead::Linear { read, offset } => (read, offset, None),
                ImageRead::Compute(job) => (job.read, job.offset, Some(job.record)),
            };
            self.slot.dma_uploads.push(DmaUpload {
                read,
                offset,
                record: Box::new(move |rec, direct| {
                    let mut regions = regions;
                    let source = if let Some(decode) = decode {
                        decode(rec, direct);
                        buffer
                    } else if direct {
                        // Preserve the same prefix as the slot snapshot.
                        regions[0].buffer_offset = address + (regions[0].buffer_offset - offset);
                        shared
                    } else {
                        buffer
                    };
                    rec.early_commands(move |vk, cmd| upload(vk, cmd, source, regions));
                }),
            });
        } else if early {
            self.rec
                .early_commands(move |vk, cmd| upload(vk, cmd, buffer, regions));
        } else {
            self.rec
                .commands(move |vk, cmd| upload(vk, cmd, buffer, regions));
        }
        self.frame_costs.uploads.record += now_nanos() - began;
        view
    }

    /// Reserve before borrowing scratch, since a flush may restart this draw.
    fn untile_volume_guest(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        bytes: u32,
        (width, height, depth): (u32, u32, u32),
        origin: (u32, u32),
    ) -> Result<u64, String> {
        let packed_bytes = (width * height * depth * 4) as usize;
        let offset = self.reserve(packed_bytes as u64)?;
        let mut source = std::mem::take(&mut self.source_scratch);
        source.resize(bytes as usize, 0);
        bus.read_bytes(address, &mut source);
        let mapped = self.slot.upload.mapped().expect("mapped");
        // SAFETY: reserved space of the mapped upload buffer; the GPU reads it after submission.
        let dst =
            unsafe { std::slice::from_raw_parts_mut(mapped.add(offset as usize), packed_bytes) };
        untile_volume(&source, width, height, depth, origin, dst);
        self.source_scratch = source;
        Ok(offset)
    }

    /// A 3D texture (SQ_TEX_2 for 3D: width - 1 in bits 0-10, height - 1 in 11-21, depth - 1
    /// in 22-31). Linear 8:8:8:8 slices follow each other at the row pitch and padded slice
    /// height. Tiled volumes use whole blocks, including any packed levels.
    pub(super) fn texture_volume(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        words: &[u32; 6],
        fetch: &FetchConstant,
    ) -> Result<(SampledView, TextureMemoKind), String> {
        if fetch.format != FORMAT_8_8_8_8 {
            return Err(format!("3D texture format {}", fetch.format));
        }
        let (width, height, depth) = (
            (words[2] & 0x7FF) + 1,
            ((words[2] >> 11) & 0x7FF) + 1,
            ((words[2] >> 22) & 0x3FF) + 1,
        );
        let pitch = fetch.pitch.max(width);
        // In u64 before the limit: 2048x2048x1024 wrapped to 0 in u32 and passed it
        let bytes = match fetch.tiled {
            true => tiled_volume_bytes(width, height, depth).ok_or_else(|| {
                format!("tiled 3D texture {width}x{height}x{depth} wider or taller than a block")
            })?,
            false => linear_volume_bytes(pitch, height, depth),
        };
        if bytes > UPLOAD_BYTES / 2 {
            return Err(format!("3D texture {width}x{height}x{depth} too large"));
        }
        let bytes = bytes as u32;
        let swizzle_key = (words[3] >> 1) & 0xFFF;
        // A packed base has the same origin in each tiled slice (a 16³ colour
        // table starts at x = 16). The smaller levels occupy the other corner.
        let origin = if fetch.tiled {
            packed_base_offset(words, width, height)
        } else {
            None
        };
        let mips = TextureMips {
            packed_base: origin.is_some(),
            ..TextureMips::BASE
        };
        let upload = match self.lookup_guest_texture(bus, words, address, bytes, mips.key()) {
            GuestTexture::Cached(ready) => return Ok(ready),
            GuestTexture::Upload(upload) => upload,
        };
        let key = upload.key;
        self.materialize_texture_source(bus, address, bytes);
        // Watched before the copy: a write during or after it shows up at the next check
        let watch = now_nanos();
        self.watch_texture(bus, &key, address, bytes);
        self.frame_costs.uploads.watch += now_nanos() - watch;
        let fresh = upload.needs_image();
        // Volumes historically count replaced images with new uploads.
        let reason = if fresh {
            UploadReason::Missing
        } else {
            UploadReason::MemoryWritten
        };
        self.upload_reasons[reason as usize] += 1;
        let early = fresh || self.texture_writable_early(&key);
        self.begin_texture_upload(early);
        let began = now_nanos();
        let (offset, row_length, image_height, read) = if fetch.tiled {
            let offset = self.untile_volume_guest(
                bus,
                address,
                bytes,
                (width, height, depth),
                origin.unwrap_or_default(),
            )?;
            (offset, 0, 0, None)
        } else if let Some(rows) = self
            .textures
            .get(&key)
            .filter(|texture| !fresh && texture.volatility.changed.is_some())
            .and_then(|texture| texture.volume_rows)
        {
            // Only the private snapshot is packed. In-place DMA and its
            // pre-submit fallback must keep the original guest strides.
            let offset = self.reserve(rows.packed_bytes() as u64)?;
            let mapped = self.slot.upload.mapped().expect("mapped");
            // SAFETY: the current slot owns this fresh reservation until retirement.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(mapped.add(offset as usize), rows.packed_bytes())
            };
            let hash = rows.snapshot(bus, address, dst);
            let texture = self.textures.get_mut(&key).expect("polled texture");
            let sample = texture.volatility.changed.as_mut().expect("polled volume");
            sample.submission = self.submissions;
            sample.hash = hash;
            (offset, 0, 0, None)
        } else {
            let (offset, read) = self.linear_source(bus, &key, bytes, early)?;
            (offset, pitch, texture_slice_rows(height, depth), read)
        };
        self.frame_costs.uploads.read += now_nanos() - began;
        if fresh {
            let content = bus.physical_bytes(key.0, bytes as usize).map(bytes_hash);
            self.replace_cached_texture(key, bytes, content, |ctx| {
                ctx.image_3d(
                    width,
                    height,
                    depth,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    endian_swizzle_mapping(swizzle_key, fetch.endian),
                )
            })?;
            if !fetch.tiled {
                self.textures.get_mut(&key).expect("new volume").volume_rows =
                    VolumeRows::padded(width, height, depth, pitch);
            }
        }
        let region = vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .buffer_row_length(row_length)
            .buffer_image_height(image_height)
            .image_subresource(layers(vk::ImageAspectFlags::COLOR))
            .image_extent(vk::Extent3D {
                width,
                height,
                depth,
            });
        let view = self.commit_texture_upload(
            &key,
            fresh,
            early,
            vec![region],
            false,
            read.map(|read| ImageRead::Linear { read, offset }),
        );
        Ok(self.texture_memory_result(view, &key, words))
    }

    /// Uploads row-major `texels` directly in their Vulkan `format` (without decoding to RGBA8),
    /// applying the fetch swizzle in the image view (`replicate` broadcasts channel R across XYZW
    /// for 1-channel guest formats).
    fn upload_typed_texture(
        &mut self,
        guest: &GuestContext<'_>,
        source: TypedSource<'_>,
        format: vk::Format,
        levels: u32,
        replicate: bool,
    ) -> Result<SampledView, String> {
        let key = guest.upload.key;
        let (bytes, fetch) = (guest.layout.bytes, guest.fetch);
        let swizzle = key.1 & 0xFFF;
        let (width, height) = (fetch.width, fetch.height);
        if let (Some(spec), TypedSource::Texels(texels)) = (&self.texture_dump, &source) {
            if dump_wanted(spec, key.0, fetch.format) {
                self.dump_texture_file(
                    spec,
                    format!(
                        "texture-{:08x}-{width}x{height}-fmt{}-{}.raw",
                        key.0,
                        fetch.format,
                        DUMPED_TEXTURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    ),
                    texels.to_vec(),
                );
            }
        }
        let fresh = guest.upload.needs_image()
            || self
                .textures
                .get(&key)
                .is_some_and(|t| t.image.format != format || t.image.levels != levels);
        let early = fresh || self.texture_writable_early(&key);
        self.begin_texture_upload(early);
        let began = now_nanos();
        let (offset, row_length, content, dma) = match source {
            TypedSource::Rows {
                offset,
                pitch,
                read,
            } => (offset, pitch, None, read),
            TypedSource::Texels(texels) => (
                self.upload(texels)?,
                0,
                fresh.then(|| bytes_hash(texels)),
                None,
            ),
            TypedSource::BiasedDxt(blocks) => {
                let output = Output::Snorm16 {
                    signs: guest.layout.sign,
                };
                (
                    self.decode_on_gpu(blocks, guest, early, output)?,
                    0,
                    None,
                    None,
                )
            }
        };
        self.frame_costs.uploads.prepare += now_nanos() - began;
        if fresh {
            let mut usage =
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | TEST_READBACK;
            if levels > 1 {
                usage |= vk::ImageUsageFlags::TRANSFER_SRC;
            }
            self.replace_cached_texture(key, bytes, content, |ctx| {
                let components =
                    if format == vk::Format::R8G8B8A8_UNORM && fetch.format == FORMAT_8_8_8_8 {
                        endian_swizzle_mapping(swizzle, fetch.endian)
                    } else {
                        swizzle_mapping(swizzle, replicate)
                    };
                if guest.layout.cube {
                    return ctx.image_cube_mapped(width, format, usage, components);
                }
                ctx.image_levels_mapped(
                    width,
                    height,
                    format,
                    usage,
                    vk::ImageAspectFlags::COLOR,
                    levels,
                    components,
                )
            })?;
        }
        let region = vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .buffer_row_length(row_length)
            .image_subresource(layers(vk::ImageAspectFlags::COLOR).layer_count(guest.layout.faces))
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        Ok(self.commit_texture_upload(&key, fresh, early, vec![region], true, dma))
    }

    /// Signed or biased components (`texture_sign`): each texel converted from its stored
    /// bits, before any filtering.
    fn convert_signed_guest<'a>(
        &mut self,
        source: &'a mut Vec<u8>,
        guest: &GuestContext<'_>,
        bits: [u32; 4],
        compressed: bool,
    ) -> (vk::Format, u32, TypedSource<'a>) {
        let (fetch, words) = (guest.fetch, guest.words);
        let (width, height) = (fetch.width, fetch.height);
        let (sign, pitch) = (guest.layout.sign, guest.layout.pitch);
        let format = crate::texture_sign::converted_format(bits);
        let size = (width * height * crate::texture_sign::converted_bytes(format)) as usize;
        let tail = guest.layout.tail;
        let wanted = mip_levels(words, width, height);
        let levels = guest.layout.mips.levels;
        if wanted > 1 && levels == 1 {
            self.ignored_note(&format!(
                "texture format {} with signed or biased components or no image format (sign {sign:08b}): converted, base level only",
                fetch.format
            ));
        }
        // Only unsigned (00) and biased (10) channels use this integer conversion.
        // Reserve both compressed input and expanded texels in the same upload slot.
        if compressed
            && sign & 0x55 == 0
            && TextureDecoder::decodes(fetch.format)
            && self.texture_decoder.is_some()
            && self.texture_dump.is_none()
            && (source.len() as u64).next_multiple_of(256) + size as u64 <= UPLOAD_BYTES
        {
            return (format, levels, TypedSource::BiasedDxt(source));
        }

        let texels = &mut self.texel_scratch;
        frey_gpu::compressed::swap_endian(source, fetch.endian);
        let signs = crate::texture_sign::signs(sign);
        if compressed {
            texels.resize((width * height * 4) as usize, 0);
            guest.cpu_level().decode_faces(source, source.len(), texels);
            source.clear();
            source.reserve(size);
            crate::texture_sign::convert_blocks(source, texels.as_chunks::<4>().0, bits, signs);
        } else {
            texels.clear();
            texels.reserve(size);
            let layout = crate::texture_sign::element(fetch.format).expect("fixed point");
            let bytes = layout.bytes as usize;
            for y in 0..height {
                for x in 0..width {
                    let index = if fetch.tiled {
                        tiling::tiled_offset(x + tail.0, y + tail.1, pitch, layout.bytes)
                    } else {
                        (y + tail.1) * pitch + x + tail.0
                    } as usize;
                    let mut value = [0u8; 16];
                    value[..bytes].copy_from_slice(&source[index * bytes..(index + 1) * bytes]);
                    let raw =
                        crate::texture_sign::raw_components(u128::from_le_bytes(value), &layout);
                    crate::texture_sign::push_texel(texels, raw, bits, &signs, format);
                }
            }
            std::mem::swap(source, texels);
        }
        (format, levels, TypedSource::Texels(source))
    }

    /// Decodes guest bytes to 8:8:8:8, on the GPU for DXT and on the CPU otherwise, and copies
    /// them into the cached texture.
    fn upload_rgba_texture(
        &mut self,
        bus: &mut dyn GpuBus,
        source: Vec<u8>,
        guest: &GuestContext<'_>,
    ) -> Result<(SampledView, TextureMemoKind), String> {
        let began = now_nanos();
        let (offset, fresh, early) = self.decode_rgba_level(bus, source, guest)?;
        self.frame_costs.uploads.prepare += now_nanos() - began;
        self.place_rgba_image(bus, guest, offset, fresh, early, None)
    }

    /// Records how close each smaller level is to the base, when `FREY_CHECK_MIPS` is set.
    /// A level this close to the one before it shrunk is taken as found.
    fn note_mip_checks(
        &mut self,
        bus: &mut dyn GpuBus,
        words: &[u32; 6],
        fetch: &FetchConstant,
        texels: &[u8],
        address: u32,
        size: (u32, u32),
    ) {
        const CLOSE: f64 = 12.0;
        let (width, height) = size;
        let checks = crate::mip_check::check(
            bus,
            words,
            fetch.format,
            fetch.endian,
            fetch.tiled,
            texels,
            width,
            height,
        );
        for (level, lw, lh, difference) in checks {
            let entry = self.mip_checks.entry(level).or_default();
            entry.0 += 1;
            entry.1 += u32::from(difference < CLOSE);
            self.mip_worst.push((difference, format!("{address:08x} fmt {} {width}x{height} tiled {} level {level} {lw}x{lh}: {difference:.1}", fetch.format, fetch.tiled)));
            self.mip_worst.sort_by(|a, b| b.0.total_cmp(&a.0));
            self.mip_worst.truncate(8);
        }
    }

    /// Decodes one level to 8:8:8:8 on the CPU, swizzles it, and copies it into the upload buffer.
    ///
    /// The scratch buffers come back onto the renderer before the upload's result, so a full
    /// buffer still returns them.
    fn decode_rgba_on_cpu(
        &mut self,
        bus: &mut dyn GpuBus,
        source: Vec<u8>,
        guest: &GuestContext<'_>,
        early: bool,
    ) -> Result<u64, String> {
        let (fetch, words, address) = (guest.fetch, guest.words, guest.address);
        let GuestLayout {
            face_stride,
            width,
            height,
            faces,
            swizzle,
            ..
        } = guest.layout;
        let face_texels = (width * height * 4) as usize;
        // One buffer kept across uploads: a new one each texture went back to the system when
        // freed (scudo released it, 25% of the GPU thread's upload time on Adreno 830) and
        // faulted in again for the next
        let mut texels = std::mem::take(&mut self.texel_scratch);
        texels.clear();
        texels.resize(face_texels * faces as usize, 0);
        let decode_began = crate::frame_costs::now_nanos();
        guest
            .cpu_level()
            .decode_faces(&source, face_stride as usize, &mut texels);
        let swizzle_began = crate::frame_costs::now_nanos();
        self.texture_phases[0] += swizzle_began - decode_began;
        if faces == 1 && env_once!("FREY_CHECK_MIPS").is_some() {
            self.note_mip_checks(bus, words, fetch, &texels, address, (width, height));
        }
        {
            let entry = self.texture_formats.entry(fetch.format).or_default();
            entry[3] += texels.len() as u64;
            entry[4] += swizzle_began - decode_began;
        }
        swizzle_rgba8(&mut texels, swizzle);
        if let Some(spec) = &self.texture_dump {
            if dump_wanted(spec, address, fetch.format) {
                self.dump_texture_file(
                    spec,
                    format!(
                        "texture-{address:08x}-{width}x{height}-fmt{}-{}.rgba",
                        fetch.format,
                        DUMPED_TEXTURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    ),
                    texels.clone(),
                );
            }
        }
        if !early {
            // Uploading records copies and barriers: outside any pass
            self.end_pass(PassEnd::TextureUpload);
        }
        let upload_began = crate::frame_costs::now_nanos();
        self.texture_phases[1] += upload_began - swizzle_began;
        self.texture_rgba_bytes += texels.len() as u64;
        let uploaded = self.upload(&texels);
        let image_began = crate::frame_costs::now_nanos();
        self.texture_phases[2] += image_began - upload_began;
        self.texel_scratch = texels;
        self.source_scratch = source;
        uploaded
    }

    /// Guest bytes swapped, untiled, and decoded to 8:8:8:8 in the upload buffer.
    ///
    /// DXT goes through the compute pass. Every other format is decoded on the CPU, then
    /// swizzled. `fresh` is an image the cache does not already hold.
    fn decode_rgba_level(
        &mut self,
        bus: &mut dyn GpuBus,
        mut source: Vec<u8>,
        guest: &GuestContext<'_>,
    ) -> Result<(u64, bool, bool), String> {
        let (fetch, words) = (guest.fetch, guest.words);
        let GuestLayout {
            face_stride,
            width,
            height,
            ..
        } = guest.layout;
        let key = guest.upload.key;
        // DXT on the GPU (`texture_decode`): the bytes as the guest holds them, swapped, untiled
        // and decoded by a compute pass
        let on_gpu = self.texture_decoder.is_some()
            && TextureDecoder::decodes(fetch.format)
            && self.texture_dump.is_none()
            && face_stride % 4 == 0;
        if fetch.format != FORMAT_24_8 && !on_gpu {
            frey_gpu::compressed::swap_endian(&mut source, fetch.endian);
        }
        if fetch.tiled && packed_tail_unknown(words, width, height) {
            *self
                .ignored_fetch
                .entry(format!(
                    "base level {width}x{height} in a packed mip tail read at the tile's corner"
                ))
                .or_default() += 1;
        }
        let fresh = guest.upload.needs_image();
        let early = fresh || self.texture_writable_early(&key);
        if early {
            self.early_uploads += 1;
        }
        let offset = if on_gpu {
            if !early {
                self.end_pass(PassEnd::TextureUpload);
            }
            let output = Output::Rgba8 {
                swizzle: guest.layout.swizzle,
            };
            let decoded = self.decode_on_gpu(&source, guest, early, output);
            self.source_scratch = source;
            decoded?
        } else {
            self.decode_rgba_on_cpu(bus, source, guest, early)?
        };
        Ok((offset, fresh, early))
    }

    /// The cached image for these pages, created when it is missing, and the copy of the
    /// decoded texels into it.
    fn place_rgba_image(
        &mut self,
        bus: &mut dyn GpuBus,
        guest: &GuestContext<'_>,
        offset: u64,
        fresh: bool,
        early: bool,
        read: Option<ImageRead>,
    ) -> Result<(SampledView, TextureMemoKind), String> {
        let GuestLayout {
            width,
            height,
            faces,
            bytes,
            sign,
            cube,
            ..
        } = guest.layout;
        let key = guest.upload.key;
        let image_began = crate::frame_costs::now_nanos();
        if guest.upload.needs_image() {
            let usage = vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC;
            let format = if sign & GAMMA_RGB_MASK == GAMMA_RGB {
                vk::Format::R8G8B8A8_SRGB
            } else {
                vk::Format::R8G8B8A8_UNORM
            };
            let levels = guest.layout.mips.levels;
            let content = bus.physical_bytes(key.0, bytes as usize).map(bytes_hash);
            self.replace_cached_texture(key, bytes, content, |ctx| {
                if cube {
                    ctx.image_cube(width, format, usage)
                } else {
                    ctx.image_levels(
                        width,
                        height,
                        format,
                        usage,
                        vk::ImageAspectFlags::COLOR,
                        levels,
                    )
                }
            })?;
        }
        self.texture_phases[3] += crate::frame_costs::now_nanos() - image_began;
        let region = vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .image_subresource(layers(vk::ImageAspectFlags::COLOR).layer_count(faces))
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        let view = self.commit_texture_upload(&key, fresh, early, vec![region], true, read);
        Ok(self.texture_memory_result(view, &key, guest.words))
    }

    /// Pitch, faces, and which decode this fetch uses.
    ///
    /// The format is unknown, a 1D texture is taller than one row, or the texture does not
    /// fit in the upload buffer: each of those is an error, and nothing is read.
    fn layout_guest_texture(
        &mut self,
        words: &[u32; 6],
        fetch: &FetchConstant,
        address: u32,
        dimension: u32,
    ) -> Result<GuestLayout, String> {
        let words = *words;
        let mut fetch = *fetch;
        // Elements: 8:8:8:8 texels, or 4×4 blocks of a compressed format
        let (block, element) = texture_source_element(fetch.format).ok_or_else(|| {
            format!(
                "texture format {} ({}x{} at {address:08X})",
                fetch.format, fetch.width, fetch.height
            )
        })?;
        // 1D: a row, sampled as a 2D texture one texel high (Fable II's 512×1 float tables;
        // the second coordinate cannot leave the row). Longer than the 2D size field: not yet
        if dimension == TEXTURE_DIMENSION_1D && fetch.height != 1 {
            return Err(format!(
                "texture dimension 1D, {}x{}",
                fetch.width, fetch.height
            ));
        }
        let (width, height) = (fetch.width, fetch.height);
        if width as u64 * height as u64 * 4 > UPLOAD_BYTES as u64 / 2 {
            return Err(format!(
                "texture {width}x{height} larger than the upload buffer"
            ));
        }
        let (left, top) = packed_base_offset(&words, width, height).unwrap_or_default();
        let tail = (left / block, top / block);
        // A missing pitch normally implies tight rows. A horizontal tail
        // instead needs the first pitch unit to hold its left padding too.
        if !fetch.tiled && left != 0 && fetch.pitch == 0 {
            fetch.pitch = tiling::TILE;
        }
        let pitch = fetch.pitch.max(width);
        let (blocks_x, blocks_y) = (width.div_ceil(block), height.div_ceil(block));
        let pitch_blocks = pitch.div_ceil(block);
        // In u64 with the cube's faces before the limit: a wide pitch times six faces
        // wrapped in u32
        let face_bytes = texture_source_face_bytes(&fetch, block, element, tail.1);
        // Cube maps: six square faces one after another (`texture_source_face_stride`)
        let cube = dimension == TEXTURE_DIMENSION_CUBE && width == height;
        let (faces, face_stride) = if cube {
            (
                crate::context::CUBE_FACES,
                texture_source_face_stride(&fetch, block, element),
            )
        } else {
            (1, face_bytes)
        };
        let bytes = face_stride * u64::from(faces - 1) + face_bytes;
        if bytes > UPLOAD_BYTES / 2 {
            return Err(format!(
                "texture {width}x{height} ({bytes} bytes) larger than the upload buffer"
            ));
        }
        let (bytes, face_stride) = (bytes as u32, face_stride as u32);
        let (sign, swizzle) = ((words[0] >> 2) & 0xFF, (words[3] >> 1) & 0xFFF);
        let native_format = if faces == 1
            && native_compressed()
            && self.texture_decoder.is_some()
            && self.texture_dump.is_none()
        {
            native_compressed_format(fetch.format, sign)
        } else {
            None
        };
        // A native BC format already represents the requested component signs.
        let sign_conv = if faces == 1 && native_format.is_none() {
            sign_conversion(fetch.format, sign, false)
        } else {
            None
        };
        // A signed R8 or R16 fetch is converted before sampling. Unlike a direct
        // typed upload, the converted image may have a generated mip chain.
        let mips = if native_format.is_some() {
            TextureMips::native(&words, width, height)
        } else if let Some((bits, _)) = sign_conv {
            let mut mips = TextureMips::generated(&words, width, height);
            let format = crate::texture_sign::converted_format(bits);
            if mips.levels > 1
                && !self
                    .samplers
                    .supports_linear_blit(&self.context.device, format)
            {
                mips.levels = 1;
            }
            mips
        } else if cube || (element == 1 && !fetch.tiled) || typed_texels(fetch.format).is_some() {
            TextureMips {
                packed_base: tail != (0, 0),
                ..TextureMips::BASE
            }
        } else {
            TextureMips::generated(&words, width, height)
        };
        Ok(GuestLayout {
            block,
            element,
            width,
            height,
            pitch,
            pitch_blocks,
            tail,
            blocks_x,
            blocks_y,
            cube,
            faces,
            face_stride,
            bytes,
            sign,
            swizzle,
            native_format,
            sign_conv,
            mips,
        })
    }

    /// Notes taken when an upload is about to read guest memory, not when the cache already
    /// holds the image.
    ///
    /// A texture inside a resolve output, a large upload, and fetch fields this path does not
    /// apply yet.
    fn note_guest_upload(&mut self, guest: &GuestContext<'_>, dimension: u32) {
        let GuestContext {
            address,
            words,
            fetch,
            layout,
            upload,
        } = *guest;
        let GuestLayout {
            width,
            height,
            cube,
            sign,
            ..
        } = layout;
        let reason = upload.reason as usize;
        // A texture inside a resolve output but not at its start is read from memory, which
        // may not hold that output (tiles of bands and float outputs are kept on the GPU):
        // named in the report (black "photo" effects). Looked for when the texture is read,
        // not at each draw of it (every output compared for every texture of every draw)
        if let Some((&base, resolved)) = self
            .resolved
            .iter()
            .find(|(&base, r)| address > base && address < r.memory.bytes().1)
        {
            let note =
                format!(
                "texture {address:08X} ({}x{} format {}) inside resolve output {base:08X} ({}x{})",
                fetch.width, fetch.height, fetch.format, resolved.image.width, resolved.image.height
            );
            self.ignored_note(&note);
        }
        // Large uploads by size and format, for the report (decoding is CPU work per upload)
        if width * height >= LARGE_TEXTURE_TEXELS {
            *self
                .ignored_fetch
                .entry(format!(
                    "large texture upload {width}x{height} format {} (reason {reason}) words {:08X?}",
                    fetch.format, words
                ))
                .or_default() += 1;
        }
        // Fields of the fetch constant (a2xx SQ_TEX_0/3) not applied yet: counted per upload
        let number_format = words[3] & 1;
        if fetch.format == FORMAT_24_8 {
            *self
                .ignored_fetch
                .entry("format 24_8 (depth) sampled as its top 8 bits".into())
                .or_default() += 1;
        }
        if dimension == TEXTURE_DIMENSION_CUBE && !cube {
            *self
                .ignored_fetch
                .entry("cube texture with non-square faces sampled as 2D".into())
                .or_default() += 1;
        }
        // Signed BC4/BC5 are applied as signed images (`native_compressed_format`, native path
        // only), other signed or biased components by converting the texels (`texture_sign`);
        // float formats have no use for the field
        let applied = layout.sign_conv.is_some()
            || (layout.native_format.is_some() && compressed_signed(fetch.format, sign));
        let fixed_point = crate::texture_sign::element(fetch.format).is_some()
            || frey_gpu::compressed::block_bytes(fetch.format).is_some();
        let sign_ignored =
            fixed_point && sign != 0 && sign & GAMMA_RGB_MASK != GAMMA_RGB && !applied;
        if sign_ignored || (fixed_point && number_format != 0) {
            *self
                .ignored_fetch
                .entry(format!(
                    "format {} sign xyzw {:08b} num_format {number_format}",
                    fetch.format, sign
                ))
                .or_default() += 1;
        }
    }

    /// Reserve a slot before pinning. An intervening CPU write saves the
    /// original bytes into this slot. Otherwise the copy reads guest RAM.
    fn linear_source(
        &mut self,
        bus: &mut dyn GpuBus,
        key: &crate::texture_cache_log::Key,
        bytes: u32,
        early: bool,
    ) -> Result<(u64, Option<Box<dyn frey_gpu::bus::PendingRead>>), String> {
        let offset = self.reserve(u64::from(bytes))?;
        let address = key.0;
        // Use a private snapshot for polled inputs even when a repeated
        // lookup has re-armed the version watch. A DMA pin can stall writers.
        let polled = self
            .textures
            .get_mut(key)
            .and_then(|t| t.volatility.changed.as_mut());
        let read = self
            .guest_ram
            .as_ref()
            .filter(|_| early && polled.is_none())
            .and_then(|(_, id)| bus.try_dma_read(id, address, bytes));
        if read.is_none() {
            let mapped = self.slot.upload.mapped().expect("mapped");
            // SAFETY: the fresh reservation above covers this exact range.
            // Vulkan reads it only after submission.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(mapped.add(offset as usize), bytes as usize)
            };
            bus.read_bytes(address, dst);
            if let Some(sample) = polled {
                // A writer may have raced the earlier cache lookup. Only the
                // bytes actually uploaded can identify the resulting image.
                sample.hash = bytes_hash(dst);
            }
        }
        Ok((offset, read))
    }

    fn snapshot_texture(&mut self, bus: &mut dyn GpuBus, guest: &GuestContext<'_>) -> Vec<u8> {
        let (address, fetch) = (guest.address, guest.fetch);
        let GuestLayout {
            width,
            height,
            pitch,
            bytes,
            ..
        } = guest.layout;
        let began = now_nanos();
        // Snapshot before the upload can flush a submission and wait for the GPU.
        let mut source = std::mem::take(&mut self.source_scratch);
        source.resize(bytes as usize, 0);
        bus.read_bytes(address, &mut source);
        self.frame_costs.uploads.read += now_nanos() - began;
        // FREY_DUMP_TEXTURES: the guest bytes too, as read (`.src`, pitch and tiling as the
        // fetch constant says)
        if let Some(spec) = self
            .texture_dump
            .as_ref()
            .filter(|spec| dump_wanted(spec, address, fetch.format))
        {
            self.dump_texture_file(
                spec,
                format!(
                    "texture-{address:08x}-{width}x{height}-fmt{}-pitch{pitch}-tiled{}.src",
                    fetch.format, fetch.tiled as u8
                ),
                source.clone(),
            );
        }
        source
    }

    fn upload_linear_texture(
        &mut self,
        bus: &mut dyn GpuBus,
        guest: &GuestContext<'_>,
        format: vk::Format,
        replicate: bool,
    ) -> Result<SampledView, String> {
        let began = now_nanos();
        let early = guest.upload.needs_image() || self.texture_writable_early(&guest.upload.key);
        let (offset, read) =
            self.linear_source(bus, &guest.upload.key, guest.layout.bytes, early)?;
        self.frame_costs.uploads.read += now_nanos() - began;
        let source = TypedSource::Rows {
            offset: offset + guest.linear_offset(),
            pitch: guest.layout.pitch,
            read: read.map(|read| ImageRead::Linear { read, offset }),
        };
        self.upload_typed_texture(guest, source, format, guest.layout.mips.levels, replicate)
    }

    fn upload_packed_r8(
        &mut self,
        bus: &mut dyn GpuBus,
        guest: &GuestContext<'_>,
    ) -> Result<SampledView, String> {
        let source = self.snapshot_texture(bus, guest);
        let prepare = now_nanos();
        let mut packed = std::mem::take(&mut self.texel_scratch);
        let texels = r8_texels(
            &source[guest.linear_offset() as usize..],
            guest.layout.width,
            guest.layout.pitch,
            &mut packed,
        );
        self.frame_costs.uploads.prepare += now_nanos() - prepare;
        let result = self.upload_typed_texture(
            guest,
            TypedSource::Texels(texels),
            vk::Format::R8_UNORM,
            1,
            true,
        );
        self.texel_scratch = packed;
        self.source_scratch = source;
        result
    }

    /// Resolve GPU writes to the bytes we will read before arming the watch.
    /// This may flush the submission, so it also precedes upload reservations.
    fn materialize_texture_source(&mut self, bus: &mut dyn GpuBus, address: u32, bytes: u32) {
        if bytes != 0 && bus.has_gpu_read(address, bytes) {
            let began = now_nanos();
            self.materialize_gpu_range(bus, address, bytes, true);
            self.frame_costs.uploads.materialize += now_nanos() - began;
        }
    }

    /// Guest bytes for an upload the cache does not already hold: a native BC image, or
    /// texels decoded from memory.
    fn read_guest_texture(
        &mut self,
        bus: &mut dyn GpuBus,
        guest: &GuestContext<'_>,
    ) -> Result<(SampledView, TextureMemoKind), String> {
        let (address, words, fetch) = (guest.address, guest.words, guest.fetch);
        let layout = &guest.layout;
        let GuestLayout {
            width,
            height,
            pitch,
            bytes,
            ..
        } = *layout;
        let key = guest.upload.key;
        // Native BC materializes and watches the base and mip ranges separately.
        // Other paths can read the full layout, including row padding and cube faces.
        if let Some(format) = layout.native_format {
            let view = self.texture_native(bus, guest, format)?;
            return Ok(self.texture_memory_result(view, &key, words));
        }
        self.materialize_texture_source(bus, address, bytes);
        // Count the source once, including direct reads and typed uploads.
        let entry = self.texture_formats.entry(fetch.format).or_default();
        entry[0] += 1;
        entry[1] += u64::from(layout.mips.levels > 1);
        entry[2] += u64::from(bytes);
        // Rewritten compressed blocks can stall the writer on a direct GPU
        // read. Stage them for the same decoder, but keep the page watch:
        // a second draw in this submission can already need another version.
        let stage_blocks = layout.block > 1 && guest.upload.reason == UploadReason::MemoryWritten;
        if stage_blocks {
            let texture = self.textures.get_mut(&key).expect("rewritten texture");
            texture.volatility = TextureVolatility::default();
        }
        // Watched before the copy: a write during or after it shows up at the next check
        let watch = now_nanos();
        self.watch_texture(bus, &key, address, bytes);
        self.frame_costs.uploads.watch += now_nanos() - watch;
        let refresh_r8 = layout.element == 1 && !guest.upload.needs_image();
        let linear = guest
            .linear_format()
            .filter(|_| self.texture_dump.is_none() && (self.guest_ram.is_some() || refresh_r8));
        if let Some((format, replicate)) = linear {
            let view = self.upload_linear_texture(bus, guest, format, replicate)?;
            return Ok(self.texture_memory_result(view, &key, words));
        }
        if layout.element == 1 && !fetch.tiled && layout.faces == 1 && layout.sign_conv.is_none() {
            let view = self.upload_packed_r8(bus, guest)?;
            return Ok(self.texture_memory_result(view, &key, words));
        }
        if !stage_blocks {
            if let Some(upload) = self.shared_texture(bus, guest) {
                return upload;
            }
        }
        let faces = layout.faces;
        let mut source = self.snapshot_texture(bus, guest);
        // CPU conversion can replace the guest blocks in place.
        let sparse_base = guest.staged_sparse_base(&source, self.watched_version);
        let prepare = now_nanos();
        let view = if let Some((bits, compressed)) = layout.sign_conv {
            let (format, levels, data) =
                self.convert_signed_guest(&mut source, guest, bits, compressed);
            self.frame_costs.uploads.prepare += now_nanos() - prepare;
            self.upload_typed_texture(guest, data, format, levels, false)
        } else if always_converted(fetch.format)
            || (fetch.format == FORMAT_32_32_32_FLOAT && faces > 1)
        {
            Err(format!(
                "texture format {} with {faces} faces (converted as one face only)",
                fetch.format
            ))
        } else if let Some((unit, format, replicate)) =
            typed_texels(fetch.format).filter(|&(unit, _, _)| faces == 1 || unit == 2)
        {
            frey_gpu::compressed::swap_endian(&mut source, fetch.endian);
            let size = (width, height, pitch);
            let texels = if layout.cube {
                debug_assert_eq!(unit, 2);
                Cow::Owned(typed_cube_16(
                    &source,
                    size,
                    fetch.tiled,
                    layout.face_stride,
                    layout.tail,
                ))
            } else {
                typed_face_texels(&source, size, fetch.tiled, unit, fetch.format, layout.tail)
            };
            self.frame_costs.uploads.prepare += now_nanos() - prepare;
            self.upload_typed_texture(guest, TypedSource::Texels(&texels), format, 1, replicate)
        } else {
            return self.upload_rgba_texture(bus, source, guest);
        };
        self.source_scratch = source;
        let view = view?;
        if let Some(range) = sparse_base {
            self.textures
                .get_mut(&key)
                .expect("uploaded texture")
                .sparse_base = Some(range);
        }
        Ok(self.texture_memory_result(view, &key, words))
    }

    /// A texture read from guest memory. An image already cached for these pages is reused;
    /// otherwise the texels are decoded and uploaded. Native BC, signed components, and the
    /// plain colour formats each finish the upload themselves.
    pub(super) fn upload_guest_texture(
        &mut self,
        bus: &mut dyn GpuBus,
        words: [u32; 6],
        fetch: FetchConstant,
        address: u32,
        dimension: u32,
    ) -> Result<(SampledView, TextureMemoKind), String> {
        let layout = self.layout_guest_texture(&words, &fetch, address, dimension)?;
        let mip_key = layout.mips.key();
        let upload = match self.lookup_guest_texture(bus, &words, address, layout.bytes, mip_key) {
            GuestTexture::Cached(ready) => return Ok(ready),
            GuestTexture::Upload(upload) => upload,
        };
        self.upload_reasons[upload.reason as usize] += 1;
        if upload.reason == UploadReason::MemoryWritten {
            self.texture_cache_log.rewritten(upload.key, layout.bytes);
        }
        let guest = GuestContext {
            address,
            words: &words,
            fetch: &fetch,
            layout,
            upload,
        };
        self.note_guest_upload(&guest, dimension);
        self.read_guest_texture(bus, &guest)
    }

    fn record_gpu_texels(&mut self, format: u32, bytes: u64) {
        self.texture_formats.entry(format).or_default()[3] += bytes;
        self.texture_rgba_bytes += bytes;
    }

    /// A DXT texture's level decoded on the GPU (`texture_decode`): its bytes copied as they are
    /// into the upload buffer with room for the texels after them, the compute pass recorded;
    /// the texels' offset, as `upload` gives it
    fn decode_on_gpu(
        &mut self,
        source: &[u8],
        guest: &GuestContext<'_>,
        early: bool,
        output: Output,
    ) -> Result<u64, String> {
        let fetch = guest.fetch;
        let GuestLayout {
            pitch_blocks,
            blocks_x,
            blocks_y,
            face_stride,
            faces,
            width,
            height,
            ..
        } = guest.layout;
        let began = crate::frame_costs::now_nanos();
        let bytes = if matches!(output, Output::Snorm16 { .. }) {
            8
        } else {
            4
        };
        let face_texels = u64::from(width) * u64::from(height) * bytes;
        self.record_gpu_texels(fetch.format, face_texels * u64::from(faces));
        // One reservation for both: a flush between them would split them over two buffers
        let source_room = (source.len() as u64).next_multiple_of(256);
        let base = self.reserve(source_room + face_texels * u64::from(faces))?;
        self.slot.upload.write(base, source);
        let target = base + source_room;
        let source_words = (source.len() / 4) as u64;
        let device = self.context.vk().clone();
        let buffer = self.slot.upload.handle();
        let pass = crate::texture_decode::Pass {
            cube_stride_words: guest.layout.cube.then_some(face_stride / 4),
            source_word: (base / 4) as u32,
            target_word: (target / 4) as u32,
            blocks_x,
            blocks_y,
            width,
            height,
            format: fetch.format,
            output,
            tiled: fetch.tiled,
            tail: guest.layout.tail,
            pitch_blocks,
            endian: fetch.endian,
            words: source_words as u32,
        };
        let decoder = self.texture_decoder.as_mut().expect("decoding on the GPU");
        let commands = decoder
            .prepare(&device, buffer, pass)
            .ok_or("texture decode: no descriptor set")?;
        if early {
            self.rec.early_commands(commands);
        } else {
            self.rec.commands(commands);
        }
        self.texture_phases[2] += crate::frame_costs::now_nanos() - began;
        Ok(target)
    }
}
