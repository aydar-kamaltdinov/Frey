// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Textures read from guest memory: uploads, stacked and volume layouts, native formats.

use super::*;
use crate::frame_costs::now_nanos;
use crate::texture_decode::{Output, TextureDecoder};
use std::borrow::Cow;

enum TypedSource<'a> {
    Texels(&'a [u8]),
    BiasedDxt { blocks: &'a [u8], tail: (u32, u32) },
}

/// An R8 upload can use a tightly packed guest view directly. When rows have
/// padding, gather just their visible bytes in one pass through the source.
fn r8_texels<'a>(source: &'a [u8], width: u32, pitch: u32, packed: &'a mut Vec<u8>) -> &'a [u8] {
    if width == pitch {
        return source;
    }
    let (width, pitch) = (width as usize, pitch as usize);
    packed.clear();
    packed.reserve(source.len() / pitch * width);
    for row in source.chunks_exact(pitch) {
        packed.extend_from_slice(&row[..width]);
    }
    packed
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
    blocks_x: u32,
    blocks_y: u32,
    cube: bool,
    faces: u32,
    face_stride: u32,
    bytes: u32,
    sign: u32,
    swizzle: u32,
    native: bool,
    single_channel: bool,
    sign_conv: Option<([u32; 4], bool)>,
    converted_can_mip: bool,
}

/// An image already cached for these pages, or the upload that has to replace it.
enum GuestTexture {
    Cached((SampledView, TextureMemoKind)),
    Upload(GuestUpload),
}

/// Why `lookup_guest_texture` could not reuse the cached image.
#[derive(Clone, Copy)]
struct GuestUpload {
    key: crate::texture_cache_log::Key,
    /// The cache holds an image for this key, and the upload replaces its texels.
    cached: bool,
    /// `upload_reasons`: 0 missing, 1 a different image, 2 guest memory changed.
    reason: usize,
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
    fn cpu_level(&self, tail: (u32, u32)) -> crate::texture_cpu::Level {
        let GuestLayout {
            pitch_blocks,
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

/// The fetch swizzle (SQ_TEX_3 SWIZ_X..W: 0-3 a component, 4 zero, 5 one) over decoded
/// X, Y, Z, W. Identity leaves the texels unchanged. A selector past one is read as one.
fn swizzle_rgba8(texels: &mut [u8], swizzle: u32) {
    const IDENTITY_SWIZZLE: u32 = 0 | 1 << 3 | 2 << 6 | 3 << 9;
    if swizzle == IDENTITY_SWIZZLE {
        return;
    }
    let s0 = (swizzle & 7).min(5) as usize;
    let s1 = ((swizzle >> 3) & 7).min(5) as usize;
    let s2 = ((swizzle >> 6) & 7).min(5) as usize;
    let s3 = ((swizzle >> 9) & 7).min(5) as usize;
    match (s0, s1, s2, s3) {
        (2, 1, 0, 3) => {
            for texel in texels.chunks_exact_mut(4) {
                texel.swap(0, 2);
            }
        }
        (2, 1, 0, 5) => {
            for texel in texels.chunks_exact_mut(4) {
                texel.swap(0, 2);
                texel[3] = 0xFF;
            }
        }
        (0, 1, 2, 5) => {
            for texel in texels.chunks_exact_mut(4) {
                texel[3] = 0xFF;
            }
        }
        _ => {
            for texel in texels.chunks_exact_mut(4) {
                let lut = [texel[0], texel[1], texel[2], texel[3], 0, 0xFF];
                texel[0] = lut[s0];
                texel[1] = lut[s1];
                texel[2] = lut[s2];
                texel[3] = lut[s3];
            }
        }
    }
}

/// The texels of a 32:32:32 float texture (swapped little-endian `source`, `size` = width,
/// height, pitch in texels) as four floats each, W 1
fn three_float_texels(
    source: &[u8],
    (width, height, pitch): (u32, u32, u32),
    tiled: bool,
) -> Vec<u8> {
    let texel = THREE_FLOAT_BYTES as usize;
    let mut texels = Vec::with_capacity((width * height * 16) as usize);
    for y in 0..height {
        for x in 0..width {
            let index = if tiled {
                tiling::tiled_offset(x, y, pitch, THREE_FLOAT_BYTES)
            } else {
                y * pitch + x
            } as usize;
            texels.extend_from_slice(&source[index * texel..(index + 1) * texel]);
            texels.extend_from_slice(&1.0f32.to_le_bytes());
        }
    }
    texels
}

/// A single endian-corrected face, ready for Vulkan. RGB needs a fourth
/// component and D24FS8 needs depth conversion even when the rows are tight.
fn typed_face_texels(
    source: &[u8],
    (width, height, pitch): (u32, u32, u32),
    tiled: bool,
    unit: u32,
    format: u32,
) -> Cow<'_, [u8]> {
    if format == FORMAT_32_32_32_FLOAT {
        return Cow::Owned(three_float_texels(source, (width, height, pitch), tiled));
    }
    if !tiled && width == pitch && format != FORMAT_24_8_FLOAT {
        let bytes = width as usize * height as usize * unit as usize;
        return Cow::Borrowed(&source[..bytes]);
    }
    let mut texels = gather_linear_texels(source, width, height, pitch, tiled, unit);
    if format == FORMAT_24_8_FLOAT {
        for word in texels.as_chunks_mut::<4>().0 {
            *word = crate::depth_color::clear_depth(u32::from_le_bytes(*word), true).to_le_bytes();
        }
    }
    Cow::Owned(texels)
}

/// Texels of `texel_bytes` in order, skipping the pitch's padding. Tiled texels are read at
/// their tiled address.
fn gather_linear_texels(
    source: &[u8],
    width: u32,
    height: u32,
    pitch: u32,
    tiled: bool,
    texel_bytes: u32,
) -> Vec<u8> {
    let bytes = texel_bytes as usize;
    let row = width as usize * bytes;
    let mut texels = vec![0; row * height as usize];
    if !tiled {
        for (y, dst) in texels.chunks_exact_mut(row).enumerate() {
            let at = y * pitch as usize * bytes;
            dst.copy_from_slice(&source[at..at + row]);
        }
    } else if bytes == 4 {
        tiling::unpack_tiled_32_rows(source, &mut texels, width, width, pitch, (0, 0), 0..height);
    } else {
        for y in 0..height {
            for x in 0..width {
                let at = tiling::tiled_offset(x, y, pitch, texel_bytes) as usize * bytes;
                let dst = y as usize * row + x as usize * bytes;
                texels[dst..dst + bytes].copy_from_slice(&source[at..at + bytes]);
            }
        }
    }
    texels
}

/// Writes a tiled 32-bit volume as linear texels, x then y then z.
fn untile_volume(source: &[u8], width: u32, height: u32, depth: u32, dst: &mut [u8]) {
    let mut out = 0;
    for z in 0..depth {
        for y in 0..height {
            for x in 0..width {
                let at = frey_gpu::tiling::tiled_volume_offset_32(x, y, z) as usize * 4;
                dst[out..out + 4].copy_from_slice(&source[at..at + 4]);
                out += 4;
            }
        }
    }
}

/// Levels 1.. of a native BC texture: each level's size and where its bytes sit after
/// `MIP_ADDRESS`.
///
/// Dense levels, the ones that fill their aligned place, come first. The first level that
/// does not, and every level after it, is a sparse tail. A base already in the packed tail,
/// or a zero mip address, reads no further levels. Packed chains stop when a side is 16
/// texels or less.
struct NativeMipChain {
    /// `(width, height, byte offset from MIP_ADDRESS)`.
    mips: Vec<(u32, u32, u32)>,
    full_mip_bytes: u32,
    sparse_mip_levels: Vec<crate::sparse_texture::SparseLevel>,
    sparse_mip_bytes: u32,
    mip_read_bytes: u32,
}

fn native_mip_chain(
    words: &[u32; 6],
    width: u32,
    height: u32,
    element: u32,
    tiled: bool,
    mip_address: u32,
) -> NativeMipChain {
    let wanted = mip_levels(words, width, height);
    let packed = words[5] & PACKED_MIPS != 0;
    let mut mips = Vec::new();
    let mut mip_bytes = 0u32;
    let mut full_mip_bytes = 0u32;
    let mut sparse_mip_levels = Vec::new();
    if mip_address != 0 && !in_packed_tail(words, width, height) {
        for level in 1..wanted {
            let (lw, lh) = ((width >> level).max(1), (height >> level).max(1));
            if packed && lw.min(lh) <= 16 {
                break;
            }
            let (lbx, lby) = (lw.div_ceil(4), lh.div_ceil(4));
            let lpitch = crate::mip_check::place_blocks(lw);
            let lbytes = crate::mip_check::level_bytes(lw, lh, element);
            let dense = sparse_mip_levels.is_empty()
                && crate::sparse_texture::level_is_dense(lbx, lby, lpitch, (0, 0), tiled);
            mips.push((lw, lh, mip_bytes));
            if dense {
                full_mip_bytes += lbytes;
            } else {
                sparse_mip_levels.push(crate::sparse_texture::SparseLevel {
                    offset: mip_bytes - full_mip_bytes,
                    blocks_x: lbx as u16,
                    blocks_y: lby as u16,
                    pitch_blocks: lpitch as u16,
                    tail_x: 0,
                    tail_y: 0,
                    element: element as u8,
                    tiled,
                });
            }
            mip_bytes += lbytes;
        }
    }
    let sparse_mip_bytes = if sparse_mip_levels.is_empty() {
        0
    } else {
        sparse_mip_levels
            .iter()
            .map(|l| l.offset + crate::sparse_texture::level_used_end(l))
            .max()
            .unwrap_or(0)
            .next_multiple_of(4)
            .min(mip_bytes - full_mip_bytes)
    };
    NativeMipChain {
        mips,
        full_mip_bytes,
        sparse_mip_levels,
        sparse_mip_bytes,
        mip_read_bytes: full_mip_bytes + sparse_mip_bytes,
    }
}

/// The base level's packed-tail corner and how many of its bytes are real blocks.
///
/// A level that fills its place is read whole. A level that does not, including a base
/// sitting in a packed-tail corner, is sparse: only its used blocks are watched.
struct NativeBaseRead {
    /// Packed-tail corner in blocks. `(0, 0)` when the base starts at the tile's origin.
    tail: (u32, u32),
    /// Present when the base does not fill its aligned place.
    sparse: Option<crate::sparse_texture::SparseLevel>,
    /// Bytes to watch and copy: the used blocks when sparse, otherwise the whole level.
    read_bytes: u32,
}

fn native_base_read(
    words: &[u32; 6],
    size: (u32, u32),
    blocks: (u32, u32),
    pitch_blocks: u32,
    element: u32,
    tiled: bool,
    bytes: u32,
) -> NativeBaseRead {
    let tail = match packed_base_offset(words, size.0, size.1) {
        Some((x, y)) => (x / 4, y / 4),
        None => (0, 0),
    };
    let dense = crate::sparse_texture::level_is_dense(blocks.0, blocks.1, pitch_blocks, tail, tiled);
    let sparse = (!dense).then_some(crate::sparse_texture::SparseLevel {
        offset: 0,
        blocks_x: blocks.0 as u16,
        blocks_y: blocks.1 as u16,
        pitch_blocks: pitch_blocks as u16,
        tail_x: tail.0 as u16,
        tail_y: tail.1 as u16,
        element: element as u8,
        tiled,
    });
    let read_bytes = sparse.map_or(bytes, |level| {
        crate::sparse_texture::level_used_end(&level)
            .next_multiple_of(4)
            .min(bytes)
    });
    NativeBaseRead {
        tail,
        sparse,
        read_bytes,
    }
}

/// Guest-byte rooms and decoded-block offsets of one native BC texture in the upload buffer.
///
/// The base's guest bytes come first, then the mip chain's, then each level's blocks in rows.
/// Each span is aligned to 256 bytes. `mip_blocks[n]` is the byte offset of mip n's blocks
/// from the base level's blocks.
struct NativeRooms {
    source_room: u64,
    mips_room: u64,
    mip_blocks: Vec<u64>,
    bytes: u64,
}

impl NativeRooms {
    /// Upload offset of the base level's decoded blocks, once `base` is the reserved offset.
    fn blocks_at(&self, base: u64) -> u64 {
        base + self.source_room + self.mips_room
    }
}

fn native_rooms(
    base_read_bytes: u32,
    mip_read_bytes: u32,
    width: u32,
    height: u32,
    element: u32,
    mips: &[(u32, u32, u32)],
) -> NativeRooms {
    let level_blocks = |lw: u32, lh: u32| u64::from(lw.div_ceil(4) * lh.div_ceil(4) * element);
    let source_room = u64::from(base_read_bytes).next_multiple_of(256);
    let mips_room = u64::from(mip_read_bytes).next_multiple_of(256);
    let mut mip_blocks = Vec::with_capacity(mips.len());
    let mut blocks_total = level_blocks(width, height).next_multiple_of(256);
    for &(lw, lh, _) in mips {
        mip_blocks.push(blocks_total);
        blocks_total += level_blocks(lw, lh).next_multiple_of(256);
    }
    NativeRooms {
        source_room,
        mips_room,
        mip_blocks,
        bytes: source_room + mips_room + blocks_total,
    }
}

/// The base level a native decode reads, and the fetch the whole chain shares.
struct NativeLevel {
    width: u32,
    height: u32,
    blocks_x: u32,
    blocks_y: u32,
    pitch_blocks: u32,
    tail: (u32, u32),
    read_bytes: u32,
    format: u32,
    tiled: bool,
    endian: u32,
}

/// Decode passes for the base level and each mip. The base keeps its packed-tail corner;
/// a mip is read from its own place. Blocks only, with no swizzle.
fn native_decode_passes(
    base: u64,
    rooms: &NativeRooms,
    level: NativeLevel,
    mips: &[(u32, u32, u32)],
    mip_read_bytes: u32,
) -> Vec<crate::texture_decode::Pass> {
    let NativeLevel {
        width,
        height,
        blocks_x,
        blocks_y,
        pitch_blocks,
        tail,
        read_bytes,
        format,
        tiled,
        endian,
    } = level;
    let blocks_at = rooms.blocks_at(base);
    let mut passes = vec![crate::texture_decode::Pass {
        source_word: (base / 4) as u32,
        target_word: (blocks_at / 4) as u32,
        blocks_x,
        blocks_y,
        width,
        height,
        format,
        output: Output::Blocks,
        tiled,
        tail,
        pitch_blocks,
        endian,
        words: read_bytes / 4,
    }];
    for (n, &(lw, lh, offset)) in mips.iter().enumerate() {
        passes.push(crate::texture_decode::Pass {
            source_word: ((base + rooms.source_room + u64::from(offset)) / 4) as u32,
            target_word: ((blocks_at + rooms.mip_blocks[n]) / 4) as u32,
            blocks_x: lw.div_ceil(4),
            blocks_y: lh.div_ceil(4),
            width: lw,
            height: lh,
            format,
            output: Output::Blocks,
            tiled,
            tail: (0, 0),
            pitch_blocks: crate::mip_check::place_blocks(lw),
            endian,
            words: (mip_read_bytes - offset) / 4,
        });
    }
    passes
}

/// Copies of the decoded blocks into the image: the base, then mip n at level n + 1.
fn native_copy_regions(
    blocks_at: u64,
    width: u32,
    height: u32,
    mip_blocks: &[u64],
    mips: &[(u32, u32, u32)],
) -> Vec<vk::BufferImageCopy> {
    let mut regions = vec![vk::BufferImageCopy::default()
        .buffer_offset(blocks_at)
        .image_subresource(layers(vk::ImageAspectFlags::COLOR))
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })];
    for (n, &(lw, lh, _)) in mips.iter().enumerate() {
        regions.push(
            vk::BufferImageCopy::default()
                .buffer_offset(blocks_at + mip_blocks[n])
                .image_subresource(layers(vk::ImageAspectFlags::COLOR).mip_level(n as u32 + 1))
                .image_extent(vk::Extent3D {
                    width: lw,
                    height: lh,
                    depth: 1,
                }),
        );
    }
    regions
}



/// The two spans watched before a native texture's guest bytes are copied: the base, then
/// the mip chain. A sparse level names the blocks inside its span that later dirty checks hash.
struct NativeWatched<'a> {
    address: u32,
    width: u32,
    height: u32,
    format: u32,
    base_bytes: u32,
    base_version: Option<u32>,
    base_level: Option<crate::sparse_texture::SparseLevel>,
    mip_address: u32,
    mip_bytes: u32,
    /// Dense prefix of the mip bytes. The sparse tail, when there is one, follows it.
    full_mip_bytes: u32,
    sparse_mip_address: u32,
    sparse_mip_bytes: u32,
    /// `Some` when the mip tail is sparse. The inner version is the watch taken before the copy.
    sparse_mip_version: Option<Option<u32>>,
    sparse_mip_levels: &'a [crate::sparse_texture::SparseLevel],
}

impl VulkanRenderer {
    /// `FREY_DUMP_TEXTURES` is `<dir>[,<hex address>]`. The file is written in that directory.
    fn dump_texture_file(&self, spec: &str, name: String, bytes: Vec<u8>) {
        let directory = spec.split(',').next().unwrap_or(spec);
        Self::write_dump((format!("{directory}/{name}"), bytes));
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
                words: key.2,
                bytes,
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
    ) -> SampledView {
        let began = now_nanos();
        let texture = self.textures.get_mut(key).expect("cached texture");
        texture.copied(self.watched_version);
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
        // SAFETY: copies from our upload buffer into the texture
        let upload = move |device: &ash::Device, command: vk::CommandBuffer| unsafe {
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
        if early {
            self.rec.early_commands(upload);
        } else {
            self.rec.commands(upload);
        }
        self.frame_costs.uploads.record += now_nanos() - began;
        view
    }

    /// The image to sample for fetch constant `constant`: a resolve's output at its address, or
    /// the texture uploaded from guest memory (again when its pages were written).
    /// A 3D texture (SQ_TEX_2 for 3D: width - 1 in bits 0-10, height - 1 in 11-21, depth - 1
    /// in 22-31). Linear 8:8:8:8 only so far (NFS MW's 32x32x32 colour grading table); slices
    /// follow each other at the row pitch and their padded slice height.



    /// Guest bytes in the upload buffer. A tiled volume is untiled after the space is reserved,
    /// so a failed reserve leaves the scratch buffer in place. A linear volume is read straight
    /// into the mapping; its row length and slice height tell the copy where each slice starts.
    fn read_volume_guest(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        bytes: u32,
        size: (u32, u32, u32),
        pitch: u32,
        tiled: bool,
    ) -> Result<(u64, u32, u32), String> {
        let (width, height, depth) = size;
        if tiled {
            // Reserve before borrowing the scratch: a failed reserve leaves the buffer in place.
            let packed_bytes = (width * height * depth * 4) as usize;
            let offset = self.reserve(packed_bytes as u64)?;
            let mut source = std::mem::take(&mut self.source_scratch);
            source.resize(bytes as usize, 0);
            bus.read_bytes(address, &mut source);
            let mapped = self.slot.upload.mapped().expect("mapped");
            // SAFETY: reserved space of the mapped upload buffer; the GPU reads it after submission.
            let dst =
                unsafe { std::slice::from_raw_parts_mut(mapped.add(offset as usize), packed_bytes) };
            untile_volume(&source, width, height, depth, dst);
            self.source_scratch = source;
            Ok((offset, 0, 0))
        } else {
            let offset = self.reserve(u64::from(bytes))?;
            let mapped = self.slot.upload.mapped().expect("mapped");
            // SAFETY: reserved space of the mapped upload buffer; the GPU reads it after submission.
            let dst =
                unsafe { std::slice::from_raw_parts_mut(mapped.add(offset as usize), bytes as usize) };
            bus.read_bytes(address, dst);
            Ok((offset, pitch, texture_slice_rows(height, depth)))
        }
    }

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
        let key_words = [
            texture_key_word0(words[0]),
            words[1] & !0x0F00,
            words[2],
            1 << 4,
        ];
        // The dimension (words[5] bits 9-10) keys it too: a 1x1 2D and 1x1x1 3D texture at one
        // address otherwise shared an image view of the wrong type
        let key = (
            address,
            swizzle_key | ((words[5] >> 9) & 3) << 12,
            key_words,
        );
        let cached = self
            .textures
            .get(&key)
            .is_some_and(|texture| texture.words == key_words && texture.bytes == bytes);
        if cached && !self.texture_dirty(bus, &key, address, bytes) {
            let view = SampledView::of(&self.textures[&key].image);
            return Ok(self.texture_memory_result(view, &key, words, bytes));
        }
        // Materialize any GPU-resident resolve outputs overlapping this texture before watching
        // and reading guest RAM.
        if bus.has_gpu_read(address, bytes) {
            let began = now_nanos();
            self.materialize_gpu_range(bus, address, bytes, false, true);
            self.frame_costs.uploads.materialize += now_nanos() - began;
        }
        // Watched before the copy: a write during or after it shows up at the next check
        let watch = now_nanos();
        self.watch_texture(bus, &key, address, bytes);
        self.frame_costs.uploads.watch += now_nanos() - watch;
        let fresh = !cached;
        self.upload_reasons[if fresh { 0 } else { 2 }] += 1;
        let early = fresh || self.texture_writable_early(&key);
        self.begin_texture_upload(early);
        let began = now_nanos();
        let (offset, row_length, image_height) = self.read_volume_guest(
            bus,
            address,
            bytes,
            (width, height, depth),
            pitch,
            fetch.tiled,
        )?;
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
        let view = self.commit_texture_upload(&key, fresh, early, vec![region], false);
        Ok(self.texture_memory_result(view, &key, words, bytes))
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
        let GuestUpload { key, cached, .. } = guest.upload;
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
        let fresh = !cached
            || self
                .textures
                .get(&key)
                .is_some_and(|t| t.image.format != format || t.image.levels != levels);
        let early = fresh || self.texture_writable_early(&key);
        self.begin_texture_upload(early);
        let began = now_nanos();
        let (offset, content) = match source {
            TypedSource::Texels(texels) => {
                (self.upload(texels)?, fresh.then(|| bytes_hash(texels)))
            }
            TypedSource::BiasedDxt { blocks, tail } => {
                let output = Output::Snorm16 {
                    signs: guest.layout.sign,
                };
                (self.decode_on_gpu(blocks, guest, tail, early, output)?, None)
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
                let components = swizzle_mapping(swizzle, replicate);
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
            .image_subresource(layers(vk::ImageAspectFlags::COLOR).layer_count(guest.layout.faces))
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        Ok(self.commit_texture_upload(&key, fresh, early, vec![region], true))
    }
    /// Copies `area` of the colour target into the resolve output at `address` with
    /// `vkCmdCopyImage` when that is the same texels the draw would write. False leaves the
    /// draw path to do it. Not on the proprietary Adreno driver: it mapped fresh GPU memory
    /// for every such copy. `FREY_NO_COPY_IMAGE=1` keeps the draw path for comparisons.
    pub(super) fn transfer_copy(
        &mut self,
        source_key: TargetKey,
        address: u32,
        area: vk::Rect2D,
        delta: [i32; 2],
        scale: f32,
    ) -> Result<bool, String> {
        if self.context.device.driver_id == vk::DriverId::QUALCOMM_PROPRIETARY
            || scale != 1.0
            || source_key.samples > 1
            || env_once!("FREY_NO_COPY_IMAGE").is_some()
        {
            return Ok(false);
        }
        let source = self.target(source_key)?;
        let (src_image, src_format, src_width, src_height) = (
            source.image.image,
            source.image.format,
            source.image.width,
            source.image.height,
        );
        let src_x = area.offset.x + delta[0];
        let src_y = area.offset.y + delta[1];
        if src_x < 0
            || src_y < 0
            || src_x as u32 + area.extent.width > src_width
            || src_y as u32 + area.extent.height > src_height
        {
            return Ok(false);
        }
        let Some(dest) = self.resolved.get(&address) else {
            return Ok(false);
        };
        if dest.image.format != src_format {
            return Ok(false);
        }
        let (dst_image, dst_aspect, dst_layout) =
            (dest.image.image, dest.image.aspect, dest.layout);
        self.transition(source_key, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        // Even when the destination is already in the transfer layout (a new image just
        // cleared, or the previous band): the clear or the earlier copy must finish first.
        self.rec.barrier(
            dst_image,
            dst_aspect,
            dst_layout,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        if dst_layout != vk::ImageLayout::TRANSFER_DST_OPTIMAL {
            self.resolved_states += 1;
        }
        let src_offset = vk::Offset3D {
            x: src_x,
            y: src_y,
            z: 0,
        };
        let dst_offset = vk::Offset3D {
            x: area.offset.x,
            y: area.offset.y,
            z: 0,
        };
        let extent = vk::Extent3D {
            width: area.extent.width,
            height: area.extent.height,
            depth: 1,
        };
        self.rec.commands(move |device, command| {
            let layer = vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .mip_level(0)
                .base_array_layer(0)
                .layer_count(1);
            let region = vk::ImageCopy::default()
                .src_subresource(layer)
                .src_offset(src_offset)
                .dst_subresource(layer)
                .dst_offset(dst_offset)
                .extent(extent);
            // SAFETY: both images are in the transfer layouts, the region inside each
            unsafe {
                device.cmd_copy_image(
                    command,
                    src_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                )
            }
        });
        // The draw path publishes the same two facts (`copy_by_drawing`). A crop and a cube
        // of resolve outputs are copied again only when `version` changes, and a sample
        // reads the output in the shader-read layout. Without this, Fable II kept the
        // previous crop: a light path stayed visible through a house (app-0.0.115-648fb48).
        self.resolved_writes += 1;
        self.mark_written(address, area);
        let resolved = self.resolved.get_mut(&address).expect("made");
        resolved.version = self.resolved_writes;
        self.rec.barrier(
            resolved.image.image,
            resolved.image.aspect,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        resolved.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        self.transfer_copies += 1;
        Ok(true)
    }
    /// Copies `copy` into the resolve output at its address by drawing.
    pub(super) fn copy_by_drawing(&mut self, copy: DrawnCopy) -> Result<(), String> {
        let DrawnCopy {
            source,
            address,
            layer,
            area,
            delta,
            scale,
            gather,
            clamp,
        } = copy;
        if area.extent.width == 0 || area.extent.height == 0 {
            return Ok(());
        }
        self.end_pass(PassEnd::CopyByDrawing);
        self.passes_begun[1] += 1;
        let set = self.slot.descriptors.image_set(
            self.context.vk(),
            &mut self.slot_pools_added,
            ImageBindings::Copy(source),
            |device, pool| self.copier.set(device, pool, source, self.sampler),
        )?;
        let (target, format) = match layer {
            Some(face) => face,
            None => {
                self.resolved_writes += 1;
                self.mark_written(address, area);
                let resolved = self.resolved.get_mut(&address).expect("made");
                resolved.version = self.resolved_writes;
                // Only colour outputs are drawn into (`resolve` makes them so)
                if !crate::copy::FORMATS.contains(&resolved.image.format) {
                    return Err(format!(
                        "copy into a {:?} resolve output at {address:08X}",
                        resolved.image.format
                    ));
                }
                if resolved.layout != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
                    self.rec.barrier(
                        resolved.image.image,
                        resolved.image.aspect,
                        resolved.layout,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    );
                    resolved.layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                    self.resolved_states += 1;
                }
                (resolved.image.view, resolved.image.format)
            }
        };
        let copier = self.copier;
        self.rec.commands(move |device, command| {
            copier.record(
                device, command, set, target, format, area, delta, scale, gather, clamp,
            )
        });
        // A resolve output goes back to the shader-read layout now, outside any pass: left
        // as an attachment, the first draw sampling it ended its pass for the barrier, and the
        // pass mostly began again on the same targets (Fable II: 2144 of 2679 such ends)
        if layer.is_none() {
            let resolved = self.resolved.get_mut(&address).expect("made");
            self.rec.barrier(
                resolved.image.image,
                resolved.image.aspect,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            resolved.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        }
        // Its own pipeline layout and set were bound: draws bind theirs again
        self.last_binding = None;
        self.last_textures = None;
        Ok(())
    }
    /// A texture whose texels are already resolve outputs on the GPU: the whole output, a crop
    /// of it, or several outputs stacked into the fetch's height.
    pub(super) fn sample_resolved_texture(
        &mut self,
        address: u32,
        words: &[u32; 6],
        fetch: &FetchConstant,
        parts: &[Part],
    ) -> Result<(SampledView, TextureMemoKind), String> {
            for part in parts {
                let output = self.source(part.source);
                let (image, aspect, layout) =
                    (output.image.image, output.image.aspect, output.layout);
                if layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                    self.end_pass(PassEnd::ResolveOutputSampled);
                    self.rec.barrier(
                        image,
                        aspect,
                        layout,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    );
                    self.source_mut(part.source).layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                }
            }
            let first = self.source(parts[0].source);
            // An output kept as 8:8:8:8 read as 8:8:8:8, 5:6:5 or 4:4:4:4: memory's components by
            // the fetch's swizzle (`output_channels`); any other reading keeps the image's channels
            let channels = (matches!(
                fetch.format,
                FORMAT_8_8_8_8 | FORMAT_5_6_5 | FORMAT_4_4_4_4
            ) && first.image.format == vk::Format::R8G8B8A8_UNORM)
                .then(|| {
                    crate::xenos_formats::output_channels((words[3] >> 1) & 0xFFF, first.swapped)
                        // 5:6:5 has no W: it reads as one
                        .map(|channel| match channel {
                            3 if fetch.format == FORMAT_5_6_5 => 5,
                            other => other,
                        })
                });
            let first = self.source(parts[0].source);
            // The whole output at the address: itself. A texture smaller than the output (its
            // pitch padded: Gears of War's 322-wide bloom in a 352-wide output) or made of
            // rows of outputs: copied together at its size
            // A 7e3 surface resolved as 2:10:10:10 is kept as its values (`float10_alias`); in
            // memory it is its 7e3 bits, and a 2:10:10:10 texture of it reads those (Gears of
            // War 3's final pass decodes the scene's exponent and mantissa itself: given the
            // values its menu came out bright, flat and cyan). Only a draw restoring the surface
            // reads the values (`float10_restoring`)
            let cropped_memo_kind = |parts: &[Part]| -> TextureMemoKind {
                if parts.is_empty()
                    || parts.len() > MAX_MEMO_RESOLVE_PARTS
                    || parts.iter().map(|p| p.rows).sum::<u32>() != fetch.height
                {
                    return TextureMemoKind::Full { polled: false };
                }
                let mut sources = [0u32; MAX_MEMO_RESOLVE_PARTS];
                for (dst, part) in sources.iter_mut().zip(parts) {
                    let Source::Live(addr) = part.source else {
                        return TextureMemoKind::Full { polled: false };
                    };
                    *dst = addr;
                }
                TextureMemoKind::CroppedResolve {
                    sources,
                    count: parts.len() as u8,
                }
            };
            let bits = first.float10_alias
                && !self.float10_restoring
                && matches!(
                    fetch.format,
                    FORMAT_2_10_10_10 | FORMAT_2_10_10_10_AS_16_16_16_16
                );
            if bits {
                let kind = cropped_memo_kind(parts);
                return self
                    .cropped_texture_with(
                        address,
                        parts,
                        fetch.width,
                        fetch.height,
                        false,
                        crate::copy::Clamp::Float7e3Bits,
                    )
                    .map(|views| (views.view, kind));
            }
            // Gamma channels (sign 3 on X, Y and Z) decode to linear as with textures in memory:
            // Gears of War 3's menu draws a picture into an 8:8:8:8 surface in gamma space and
            // reads its output so (read undecoded the menu came out white)
            let gamma = ((words[0] >> 2) & GAMMA_RGB_MASK) == GAMMA_RGB;
            let whole = parts.len() == 1
                && parts[0].source == Source::Live(address)
                && fetch.width == first.image.width
                && fetch.height == first.image.height;
            let views = if whole {
                Views::of(&first.image)
            } else {
                self.cropped_texture(address, parts, fetch.width, fetch.height, false)?
            };
            let view = self.gamma_view(views, gamma);
            let kind = if whole {
                TextureMemoKind::WholeResolve(address)
            } else {
                cropped_memo_kind(parts)
            };
            let view = match channels {
                Some(channels) => self.channel_view(view, channels)?,
                None => view,
            };
            return Ok((view, kind));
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
        let (tail_x, tail_y) = packed_base_offset(words, width, height).unwrap_or_default();
        let tail = (tail_x / 4, tail_y / 4);
        let wanted = mip_levels(words, width, height);
        let levels = if guest.layout.converted_can_mip { wanted } else { 1 };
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
            return (format, levels, TypedSource::BiasedDxt { blocks: source, tail });
        }

        let texels = &mut self.texel_scratch;
        frey_gpu::compressed::swap_endian(source, fetch.endian);
        let signs = crate::texture_sign::signs(sign);
        if compressed {
            texels.resize((width * height * 4) as usize, 0);
            guest
                .cpu_level(tail)
                .decode_faces(source, source.len(), texels);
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
                        tiling::tiled_offset(x + tail_x, y + tail_y, pitch, layout.bytes)
                    } else {
                        y * pitch + x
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
        self.place_rgba_image(bus, guest, offset, fresh, early)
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
        tail: (u32, u32),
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
            .cpu_level(tail)
            .decode_faces(&source, face_stride as usize, &mut texels);
        let swizzle_began = crate::frame_costs::now_nanos();
        self.texture_phases[0] += swizzle_began - decode_began;
        if faces == 1 && env_once!("FREY_CHECK_MIPS").is_some() {
            self.note_mip_checks(bus, words, fetch, &texels, address, (width, height));
        }
        {
            let entry = self.texture_formats.entry(fetch.format).or_default();
            entry[0] += 1;
            entry[1] += u64::from(mip_levels(&words, width, height) > 1);
            entry[2] += source.len() as u64;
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
        let GuestUpload { cached, key, .. } = guest.upload;
        // DXT on the GPU (`texture_decode`): the bytes as the guest holds them, swapped, untiled
        // and decoded by a compute pass
        let on_gpu = self.texture_decoder.is_some()
            && TextureDecoder::decodes(fetch.format)
            && self.texture_dump.is_none()
            && face_stride % 4 == 0;
        if fetch.format != FORMAT_24_8 && !on_gpu {
            frey_gpu::compressed::swap_endian(&mut source, fetch.endian);
        }
        let tail = match packed_base_offset(words, width, height) {
            Some((x, y)) => {
                let block = if frey_gpu::compressed::block_bytes(fetch.format).is_some() {
                    4
                } else {
                    1
                };
                (x / block, y / block)
            }
            None => (0, 0),
        };
        if fetch.tiled && packed_tail_unknown(words, width, height) {
            *self
                .ignored_fetch
                .entry(format!(
                    "base level {width}x{height} in a packed mip tail read at the tile's corner"
                ))
                .or_default() += 1;
        }
        let fresh = !cached;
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
            let decoded = self.decode_on_gpu(&source, guest, tail, early, output);
            self.source_scratch = source;
            decoded?
        } else {
            self.decode_rgba_on_cpu(bus, source, guest, tail, early)?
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
        let GuestUpload { cached, key, .. } = guest.upload;
        let image_began = crate::frame_costs::now_nanos();
        if !cached {
            let usage = vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC;
            let format = if sign & GAMMA_RGB_MASK == GAMMA_RGB {
                vk::Format::R8G8B8A8_SRGB
            } else {
                vk::Format::R8G8B8A8_UNORM
            };
            let levels = mip_levels(guest.words, width, height);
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
        let view = self.commit_texture_upload(&key, fresh, early, vec![region], true);
        Ok(self.texture_memory_result(view, &key, guest.words, bytes))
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
        let fetch = *fetch;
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
        let pitch = fetch.pitch.max(width);
        let (blocks_x, blocks_y) = (width.div_ceil(block), height.div_ceil(block));
        let pitch_blocks = pitch.div_ceil(block);
        // In u64 with the cube's faces before the limit: a wide pitch times six faces
        // wrapped in u32
        let tail_rows = packed_base_offset(&words, width, height).map_or(0, |(_, y)| y / block);
        let face_bytes = texture_source_face_bytes(&fetch, block, element, tail_rows);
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
        let native = faces == 1
            && native_compressed()
            && self.texture_decoder.is_some()
            && native_compressed_format(fetch.format, sign).is_some()
            && self.texture_dump.is_none();
        let single_channel =
            faces == 1 && ((element == 1 && !fetch.tiled) || typed_texels(fetch.format).is_some());
        let sign_conv = (faces == 1)
            .then(|| sign_conversion(fetch.format, sign, native))
            .flatten();
        let converted_can_mip = sign_conv.is_none_or(|(bits, _)| {
            let format = crate::texture_sign::converted_format(bits);
            self.samplers
                .supports_linear_blit(&self.context.device, format)
        });
        Ok(GuestLayout {
            block,
            element,
            width,
            height,
            pitch,
            pitch_blocks,
            blocks_x,
            blocks_y,
            cube,
            faces,
            face_stride,
            bytes,
            sign,
            swizzle,
            native,
            single_channel,
            sign_conv,
            converted_can_mip,
        })
    }

    /// The cached image when these pages are unchanged, or the upload that replaces it.
    ///
    /// Only an upload is counted in `upload_reasons`.
    fn lookup_guest_texture(
        &mut self,
        bus: &mut dyn GpuBus,
        words: &[u32; 6],
        address: u32,
        layout: &GuestLayout,
    ) -> GuestTexture {
        let GuestLayout {
            width,
            height,
            bytes,
            native,
            cube,
            single_channel,
            converted_can_mip,
            ..
        } = *layout;
        let mip_key = texture_mip_key(
            words,
            width,
            height,
            native,
            !cube && !single_channel && converted_can_mip,
        );
        let key_words = [
            texture_key_word0(words[0]),
            words[1] & !0x0F00,
            words[2],
            mip_key,
        ];
        let swizzle_key = (words[3] >> 1) & 0xFFF;
        // The dimension (words[5] bits 9-10) keys it too: a 1x1 2D and 1x1x1 3D texture at one
        // address otherwise shared an image view of the wrong type
        let key = (
            address,
            swizzle_key | ((words[5] >> 9) & 3) << 12,
            key_words,
        );
        let existing = self.textures.get(&key);
        let cached =
            existing.is_some_and(|texture| texture.words == key_words && texture.bytes == bytes);
        let reason = if existing.is_none() {
            0
        } else if !cached {
            1
        } else if self.texture_dirty(bus, &key, address, bytes) {
            2
        } else {
            let view = SampledView::of(&self.textures[&key].image);
            return GuestTexture::Cached(self.texture_memory_result(view, &key, words, bytes));
        };
        self.upload_reasons[reason] += 1;
        if reason == 2 {
            self.texture_cache_log.rewritten(key, bytes);
        }
        GuestTexture::Upload(GuestUpload { key, cached, reason })
    }

    /// Notes taken when an upload is about to read guest memory, not when the cache already
    /// holds the image.
    ///
    /// A texture inside a resolve output, a large upload, and fetch fields this path does not
    /// apply yet.
    fn note_guest_upload(
        &mut self,
        words: &[u32; 6],
        fetch: &FetchConstant,
        address: u32,
        dimension: u32,
        layout: &GuestLayout,
        reason: usize,
    ) {
        let GuestLayout {
            width,
            height,
            cube,
            faces,
            sign,
            native,
            ..
        } = *layout;
        // A texture inside a resolve output but not at its start is read from memory, which
        // may not hold that output (tiles of bands and float outputs are kept on the GPU):
        // named in the report (black "photo" effects). Looked for when the texture is read,
        // not at each draw of it (every output compared for every texture of every draw)
        if let Some((&base, resolved)) = self.resolved.iter().find(|(&base, r)| {
            address > base && address < r.memory.bytes().1
        }) {
            let note = format!(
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
        let converted = faces == 1 && sign_conversion(fetch.format, sign, native).is_some();
        let applied = (native && compressed_signed(fetch.format, sign)) || converted;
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

    /// Guest bytes for an upload the cache does not already hold: a native BC image, or
    /// texels decoded from memory.
    ///
    /// GPU-resident resolve output overlapping these pages is written to memory first.
    fn read_guest_texture(
        &mut self,
        bus: &mut dyn GpuBus,
        words: &[u32; 6],
        fetch: &FetchConstant,
        address: u32,
        layout: &GuestLayout,
        upload: &GuestUpload,
    ) -> Result<(SampledView, TextureMemoKind), String> {
        let guest = GuestContext {
            address,
            words,
            fetch,
            layout: *layout,
            upload: *upload,
        };
        let GuestLayout {
            width,
            height,
            pitch,
            bytes,
            native,
            ..
        } = *layout;
        let key = upload.key;
        // Materialize any GPU-resident resolve outputs overlapping this texture before watching
        // and reading guest RAM (e.g. format-reinterpreted or mipmapped textures whose faces/mips
        // were resolved on the GPU).
        if bus.has_gpu_read(address, bytes) {
            let began = now_nanos();
            self.materialize_gpu_range(bus, address, bytes, false, true);
            self.frame_costs.uploads.materialize += now_nanos() - began;
        }
        // DXT as native BC images: the guest's bytes read straight into the upload buffer
        // (`texture_native` watches base and mip ranges with their exact sparse extents)
        if native {
            let view = self.texture_native(bus, &guest)?;
            return Ok(self.texture_memory_result(view, &key, words, bytes));
        }
        // Watched before the copy: a write during or after it shows up at the next check
        let watch = now_nanos();
        self.watch_texture(bus, &key, address, bytes);
        self.frame_costs.uploads.watch += now_nanos() - watch;
        let began = now_nanos();
        let linear_r8 =
            layout.element == 1 && !fetch.tiled && layout.faces == 1 && layout.sign_conv.is_none();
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
                    fetch.format,
                    fetch.tiled as u8
                ),
                source.clone(),
            );
        }
        let prepare = now_nanos();
        let faces = layout.faces;
        let view = if linear_r8 {
            let mut packed = std::mem::take(&mut self.texel_scratch);
            let texels = r8_texels(&source, width, pitch, &mut packed);
            self.frame_costs.uploads.prepare += now_nanos() - prepare;
            let result = self.upload_typed_texture(
                &guest,
                TypedSource::Texels(texels),
                vk::Format::R8_UNORM,
                1,
                true,
            );
            self.texel_scratch = packed;
            result
        } else if let Some((bits, compressed)) = layout.sign_conv {
            let (format, levels, data) = self.convert_signed_guest(&mut source, &guest, bits, compressed);
            self.frame_costs.uploads.prepare += now_nanos() - prepare;
            self.upload_typed_texture(&guest, data, format, levels, false)
        } else if always_converted(fetch.format)
            || (fetch.format == FORMAT_32_32_32_FLOAT && faces > 1)
        {
            Err(format!(
                "texture format {} with {faces} faces (converted as one face only)",
                fetch.format
            ))
        } else if let Some((unit, format, replicate)) = typed_texels(fetch.format)
            .filter(|&(unit, _, _)| faces == 1 || unit == 2)
        {
            frey_gpu::compressed::swap_endian(&mut source, fetch.endian);
            let face_texels = |face| {
                typed_face_texels(
                    face,
                    (width, height, pitch),
                    fetch.tiled,
                    unit,
                    fetch.format,
                )
            };
            let texels = if layout.cube {
                // Vulkan packs the six faces together without the guest stride padding.
                let mut packed = Vec::with_capacity((width * height * unit * faces) as usize);
                for face in source.chunks(layout.face_stride as usize) {
                    packed.extend_from_slice(&face_texels(face));
                }
                Cow::Owned(packed)
            } else {
                face_texels(&source)
            };
            self.frame_costs.uploads.prepare += now_nanos() - prepare;
            self.upload_typed_texture(&guest, TypedSource::Texels(&texels), format, 1, replicate)
        } else {
            return self.upload_rgba_texture(bus, source, &guest);
        };
        self.source_scratch = source;
        Ok(self.texture_memory_result(view?, &key, words, bytes))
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
        let upload = match self.lookup_guest_texture(bus, &words, address, &layout) {
            GuestTexture::Cached(ready) => return Ok(ready),
            GuestTexture::Upload(upload) => upload,
        };
        self.note_guest_upload(&words, &fetch, address, dimension, &layout, upload.reason);
        self.read_guest_texture(bus, &words, &fetch, address, &layout, &upload)
    }

    /// A stacked resolve, an invalid constant, a cube, a volume, or packed depth.
    ///
    /// `None` is an ordinary 2D texture. A resolve overwritten at this address is dropped
    /// here, before a volume or packed depth is chosen.
    fn texture_before_parts(
        &mut self,
        bus: &mut dyn GpuBus,
        words: &[u32; 6],
    ) -> Result<Option<(SampledView, TextureMemoKind)>, String> {
        let words = *words;
        let fetch = FetchConstant::decode(&words);
        let address = frey_gpu::bus::physical_address(fetch.base);
        let dimension = (words[5] >> 9) & 3;
        if dimension == TEXTURE_DIMENSION_2D
            && words[1] & TEXTURE_STACKED != 0
            && self.resolved.contains_key(&address)
        {
            return self
                .texture_stacked(address, &words, &fetch)
                .map(|view| Some((view, TextureMemoKind::Full { polled: false })));
        }
        // What the GPU returns for a constant never set is not documented; zero is our choice
        // and is reported. Fight Night Round 3 samples one weighted by a zero constant in the
        // pass that puts its menu on screen, so failing the draw left the screen black.
        if never_set(&words) && dimension != TEXTURE_DIMENSION_3D {
            self.ignored_note(
                "texture fetch constant never set sampled as zero (undocumented)",
            );
            let view = if dimension == TEXTURE_DIMENSION_CUBE && is_square_cube(&words) {
                SampledView::of(&self.blank_cube)
            } else {
                SampledView::of(&self.blank)
            };
            let blank = TextureMemoKind::Memory {
                polled: false,
                footprint: TextureFootprint::default(),
            };
            return Ok(Some((view, blank)));
        }
        if dimension == TEXTURE_DIMENSION_CUBE && is_square_cube(&words) {
            if let Some(view) = self.resolved_cube(address, fetch.width)? {
                return Ok(Some((view, TextureMemoKind::Full { polled: false })));
            }
            if self.resolved.contains_key(&address) {
                self.ignored_note(
                    "cube texture over a resolve output not square-faced: blank cube",
                );
                return Ok(Some((
                    SampledView::of(&self.blank_cube),
                    TextureMemoKind::Full { polled: false },
                )));
            }
        }
        self.resolve_overwritten(bus, address);
        if dimension == TEXTURE_DIMENSION_3D {
            return self.texture_volume(bus, address, &words, &fetch).map(Some);
        }
        self.sample_packed_depth(&words, &fetch, address)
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

    /// An ordinary 2D texture: the resolve outputs that cover it, or guest bytes when they
    /// do not.
    ///
    /// Cells of a resolve are adopted first. A CPU write over another output drops that
    /// output, and the parts are read again.
    fn sample_texture_parts(
        &mut self,
        bus: &mut dyn GpuBus,
        words: [u32; 6],
    ) -> Result<(SampledView, TextureMemoKind), String> {
        let fetch = FetchConstant::decode(&words);
        let address = frey_gpu::bus::physical_address(fetch.base);
        let dimension = (words[5] >> 9) & 3;
        let mut parts = self.texture_parts(&fetch, address);
        if let TextureParts::Cells(cells) = &parts {
            self.adopt_cells(bus, &fetch, address, cells)?;
            parts = self.texture_parts(&fetch, address);
        }
        // A CPU write over another output read here drops it (`resolve_overwritten`): looked
        // up again without it
        if let TextureParts::Outputs(list) = &parts {
            let sources: Vec<u32> = list
                .iter()
                .filter_map(|part| match part.source {
                    Source::Live(source) if source != address => Some(source),
                    _ => None,
                })
                .collect();
            let mut dropped = false;
            for source in sources {
                dropped |= self.resolve_overwritten(bus, source);
            }
            if dropped {
                parts = self.texture_parts(&fetch, address);
            }
        }
        if let TextureParts::Outputs(parts) = parts {
            return self.sample_resolved_texture(address, &words, &fetch, &parts);
        }
        self.upload_guest_texture(bus, words, fetch, address, dimension)
    }

    /// A texture the cache does not already hold.
    ///
    /// A stacked resolve, an invalid constant, a cube, a volume, or packed depth is sampled
    /// here. An ordinary 2D texture comes from its resolve parts or from guest memory.
    pub(super) fn texture_uncached(
        &mut self,
        bus: &mut dyn GpuBus,
        words: [u32; 6],
    ) -> Result<(SampledView, TextureMemoKind), String> {
        if let Some(sampled) = self.texture_before_parts(bus, &words)? {
            return Ok(sampled);
        }
        self.sample_texture_parts(bus, words)
    }

    /// A DXT texture's level decoded on the GPU (`texture_decode`): its bytes copied as they are
    /// into the upload buffer with room for the texels after them, the compute pass recorded;
    /// the texels' offset, as `upload` gives it
    fn decode_on_gpu(
        &mut self,
        source: &[u8],
        guest: &GuestContext<'_>,
        tail: (u32, u32),
        early: bool,
        output: Output,
    ) -> Result<u64, String> {
        let (fetch, words) = (guest.fetch, guest.words);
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
        {
            let entry = self.texture_formats.entry(fetch.format).or_default();
            entry[0] += 1;
            entry[1] += u64::from(mip_levels(words, width, height) > 1);
            entry[2] += source.len() as u64;
            entry[3] += face_texels * u64::from(faces);
        }
        self.texture_rgba_bytes += face_texels * u64::from(faces);
        // One reservation for both: a flush between them would split them over two buffers
        let source_room = (source.len() as u64).next_multiple_of(256);
        let base = self.reserve(source_room + face_texels * u64::from(faces))?;
        self.slot.upload.write(base, source);
        let target = base + source_room;
        let source_words = (source.len() / 4) as u64;
        let device = self.context.vk().clone();
        let buffer = self.slot.upload.handle();
        for face in 0..u64::from(faces) {
            let first_word = face * u64::from(face_stride) / 4;
            let pass = crate::texture_decode::Pass {
                source_word: (base / 4 + first_word) as u32,
                target_word: ((target + face * face_texels) / 4) as u32,
                blocks_x,
                blocks_y,
                width,
                height,
                format: fetch.format,
                output,
                tiled: fetch.tiled,
                tail,
                pitch_blocks,
                endian: fetch.endian,
                words: source_words.saturating_sub(first_word) as u32,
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
        }
        self.texture_phases[2] += crate::frame_costs::now_nanos() - began;
        Ok(target)
    }

    /// Copies the watched guest bytes into the reserved rooms and keeps a sparse range for
    /// each span that does not fill its tiles.
    ///
    /// A span of all zeros was never written (an unfilled mip chain reads as black, a normal
    /// map's as (-1, -1, -1)) and is named in the report. The ranges hash the bytes just
    /// copied, before anything else writes the upload buffer.
    fn read_native_guest(
        &mut self,
        bus: &mut dyn GpuBus,
        mapped: *mut u8,
        base: u64,
        source_room: u64,
        watched: NativeWatched<'_>,
    ) -> (
        Option<crate::sparse_texture::SparseRange>,
        Option<crate::sparse_texture::SparseRange>,
    ) {
        let NativeWatched {
            address,
            width,
            height,
            format,
            base_bytes,
            base_version,
            base_level,
            mip_address,
            mip_bytes,
            full_mip_bytes,
            sparse_mip_address,
            sparse_mip_bytes,
            sparse_mip_version,
            sparse_mip_levels,
        } = watched;
        let began = now_nanos();
        // SAFETY: `base` and the mip room after it lie in the reserved upload mapping. The GPU
        // reads those bytes after this submission.
        unsafe {
            bus.read_bytes(
                address,
                std::slice::from_raw_parts_mut(mapped.add(base as usize), base_bytes as usize),
            );
            if mip_bytes > 0 {
                bus.read_bytes(
                    mip_address,
                    std::slice::from_raw_parts_mut(
                        mapped.add((base + source_room) as usize),
                        mip_bytes as usize,
                    ),
                );
            }
        }
        let copied = now_nanos();
        self.frame_costs.uploads.read += copied - began;
        // SAFETY: the base was just copied into the reserved upload space.
        let base_read =
            unsafe { std::slice::from_raw_parts(mapped.add(base as usize), base_bytes as usize) };
        if base_read.iter().all(|&byte| byte == 0) {
            self.ignored_note(&format!(
                "texture {address:08X} {width}x{height} format {format}: its base level ({base_bytes} bytes) is all zero"
            ));
        }
        let sparse_base = base_level.map(|level| {
            crate::sparse_texture::SparseRange::new(
                address,
                base_bytes,
                &[level],
                base_read,
                crate::sparse_texture::SparseWatch::Watched(base_version),
            )
        });
        let sparse_mips = if mip_bytes > 0 {
            // SAFETY: the levels were just copied into the reserved upload space.
            let levels_read = unsafe {
                std::slice::from_raw_parts(
                    mapped.add((base + source_room) as usize),
                    mip_bytes as usize,
                )
            };
            if levels_read.iter().all(|&byte| byte == 0) {
                self.ignored_note(&format!(
                    "texture {address:08X} {width}x{height} format {format}: its mip levels at {mip_address:08X} ({mip_bytes} bytes) are all zero"
                ));
            }
            sparse_mip_version.map(|version| {
                let tail_slice = &levels_read[full_mip_bytes as usize..];
                crate::sparse_texture::SparseRange::new(
                    sparse_mip_address,
                    sparse_mip_bytes,
                    sparse_mip_levels,
                    tail_slice,
                    crate::sparse_texture::SparseWatch::Watched(version),
                )
            })
        } else {
            None
        };
        self.frame_costs.uploads.prepare += now_nanos() - copied;
        (sparse_base, sparse_mips)
    }

    /// A DXT texture as a native BC image (`native_compressed`) with the guest's own mip levels:
    /// SQ_TEX_5 MIP_ADDRESS holds level 1, levels follow each in a place of power-of-two block
    /// rows and columns (at least 32) aligned to 4 KiB (`mip_check`, checked on GoW and Forza:
    /// FREY_CHECK_MIPS); levels from the packed tail on (smaller side 16 texels and less) are not
    /// read, the image stops before them. The blocks are swapped and untiled by the compute pass
    /// (`texture_decode`, blocks only) and copied into their levels.
    fn texture_native(
        &mut self,
        bus: &mut dyn GpuBus,
        guest: &GuestContext<'_>,
    ) -> Result<SampledView, String> {
        let (address, fetch, words) = (guest.address, guest.fetch, guest.words);
        let GuestLayout {
            pitch_blocks,
            blocks_x,
            blocks_y,
            element,
            width,
            height,
            swizzle,
            sign,
            bytes,
            ..
        } = guest.layout;
        let GuestUpload { key, cached, .. } = guest.upload;
        let began = crate::frame_costs::now_nanos();
        let NativeBaseRead {
            tail,
            sparse: base_sparse_level,
            read_bytes: base_read_bytes,
        } = native_base_read(
            words,
            (width, height),
            (blocks_x, blocks_y),
            pitch_blocks,
            element,
            fetch.tiled,
            bytes,
        );
        let format = native_compressed_format(fetch.format, sign)
            .ok_or("native texture of another format")?;
        // Levels read: the base, then the guest's levels until the packed tail
        let mip_address = frey_gpu::bus::physical_address(words[5] & !0xFFF);
        let watch = now_nanos();
        let base_version = Self::version_then_watch(bus, address, base_read_bytes);
        self.frame_costs.uploads.watch += now_nanos() - watch;
        self.watched_version = base_version;
        let NativeMipChain {
            mips,
            full_mip_bytes,
            sparse_mip_levels,
            sparse_mip_bytes,
            mip_read_bytes,
        } = native_mip_chain(words, width, height, element, fetch.tiled, mip_address);
        let levels = 1 + mips.len() as u32;
        // Materialize any GPU-resident resolves overlapping the mip chain before watching and
        // reserving upload space (materialization may flush the current submission).
        if mip_read_bytes > 0 && bus.has_gpu_read(mip_address, mip_read_bytes) {
            let began = now_nanos();
            self.materialize_gpu_range(bus, mip_address, mip_read_bytes, false, true);
            self.frame_costs.uploads.materialize += now_nanos() - began;
        }
        // Watched before the copy, split between dense full-tile levels and sparse tail.
        let watch = now_nanos();
        let mips_watch = (full_mip_bytes > 0).then(|| {
            (
                mip_address,
                full_mip_bytes,
                Self::version_then_watch(bus, mip_address, full_mip_bytes),
            )
        });
        let sparse_mip_address = mip_address + full_mip_bytes;
        let sparse_mip_version = (sparse_mip_bytes > 0)
            .then(|| Self::version_then_watch(bus, sparse_mip_address, sparse_mip_bytes));
        self.frame_costs.uploads.watch += now_nanos() - watch;
        {
            let entry = self.texture_formats.entry(fetch.format).or_default();
            entry[0] += 1;
            entry[1] += u64::from(levels > 1);
            entry[2] += u64::from(base_read_bytes + mip_read_bytes);
        }
        // A new image (none under the key, or one of another format or level count), or one
        // this submission neither sampled nor wrote yet: its decode, copy and barriers go into
        // the early command buffer, before the submission's draws, and the open pass goes on
        // (`early_writes`)
        let fresh = !cached
            || self
                .textures
                .get(&key)
                .is_some_and(|t| t.image.format != format || t.image.levels != levels);
        let early = fresh || self.texture_writable_early(&key);
        self.begin_texture_upload(early);
        // Upload space: the base's bytes, the levels' bytes, then each level's blocks in rows
        let rooms = native_rooms(
            base_read_bytes,
            mip_read_bytes,
            width,
            height,
            element,
            &mips,
        );
        let base = self.reserve(rooms.bytes)?;
        // The guest's bytes straight into the upload buffer (one copy, not two)
        let mapped = self.slot.upload.mapped().expect("mapped");
        let (sparse_base, sparse_mips) = self.read_native_guest(
            bus,
            mapped,
            base,
            rooms.source_room,
            NativeWatched {
                address,
                width,
                height,
                format: fetch.format,
                base_bytes: base_read_bytes,
                base_version,
                base_level: base_sparse_level,
                mip_address,
                mip_bytes: mip_read_bytes,
                full_mip_bytes,
                sparse_mip_address,
                sparse_mip_bytes,
                sparse_mip_version,
                sparse_mip_levels: &sparse_mip_levels,
            },
        );
        let prepare = now_nanos();
        let passes = native_decode_passes(
            base,
            &rooms,
            NativeLevel {
                width,
                height,
                blocks_x,
                blocks_y,
                pitch_blocks,
                tail,
                read_bytes: base_read_bytes,
                format: fetch.format,
                tiled: fetch.tiled,
                endian: fetch.endian,
            },
            &mips,
            mip_read_bytes,
        );
        let device = self.context.vk().clone();
        let buffer = self.slot.upload.handle();
        let decoder = self.texture_decoder.as_mut().expect("decoding on the GPU");
        let commands = decoder
            .prepare_batch(&device, buffer, passes)
            .ok_or("texture decode: no descriptor set")?;
        if early {
            self.rec.early_commands(commands);
        } else {
            self.rec.commands(commands);
        }
        let image_began = crate::frame_costs::now_nanos();
        self.texture_phases[2] += image_began - began;
        self.frame_costs.uploads.prepare += image_began - prepare;
        if fresh {
            let replicate = fetch.format == frey_gpu::compressed::FORMAT_DXT5A;
            let content = bus.physical_bytes(key.0, bytes as usize).map(bytes_hash);
            self.replace_cached_texture(key, bytes, content, |ctx| {
                ctx.image_levels_mapped(
                    width,
                    height,
                    format,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageAspectFlags::COLOR,
                    levels,
                    swizzle_mapping(swizzle, replicate),
                )
            })?;
        }
        self.record_cached_texture_range(mip_address, mip_read_bytes);
        let texture = self.textures.get_mut(&key).expect("made above");
        texture.mips = mips_watch;
        texture.sparse_base = sparse_base;
        texture.sparse_mips = sparse_mips;
        self.texture_phases[3] += crate::frame_costs::now_nanos() - image_began;
        let regions = native_copy_regions(
            rooms.blocks_at(base),
            width,
            height,
            &rooms.mip_blocks,
            &mips,
        );
        let view = self.commit_texture_upload(&key, fresh, early, regions, false);
        self.native_textures += 1;
        Ok(view)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        gather_linear_texels, native_base_read, native_copy_regions, native_decode_passes,
        native_mip_chain, native_rooms, swizzle_rgba8, untile_volume,
        NativeLevel, PACKED_MIPS,
    };

    #[test]
    fn linear_r8_can_borrow_tight_rows_and_discards_padding() {
        let mut scratch = vec![255; 32];
        let source = [1, 2, 3, 99, 4, 5, 6, 98];
        let tight = super::r8_texels(&source, 4, 4, &mut scratch);
        assert_eq!(tight.as_ptr(), source.as_ptr());
        assert_eq!(tight, &source);
        assert_eq!(
            super::r8_texels(&source, 3, 4, &mut scratch),
            &[1, 2, 3, 4, 5, 6]
        );
    }

    #[test]
    fn identity_swizzle_leaves_texels() {
        let mut texels = [1, 2, 3, 4, 5, 6, 7, 8];
        swizzle_rgba8(&mut texels, 0 | 1 << 3 | 2 << 6 | 3 << 9);
        assert_eq!(texels, [1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn bgra_swizzle_swaps_red_and_blue() {
        let mut texels = [1, 2, 3, 4];
        swizzle_rgba8(&mut texels, 2 | 1 << 3 | 0 << 6 | 3 << 9);
        assert_eq!(texels, [3, 2, 1, 4]);
    }

    #[test]
    fn bgr_swizzle_swaps_red_and_blue_and_forces_opaque_alpha() {
        let mut texels = [1, 2, 3, 4];
        swizzle_rgba8(&mut texels, 2 | 1 << 3 | 0 << 6 | 5 << 9);
        assert_eq!(texels, [3, 2, 1, 0xFF]);
    }

    #[test]
    fn rgb_swizzle_forces_opaque_alpha() {
        let mut texels = [1, 2, 3, 4];
        swizzle_rgba8(&mut texels, 0 | 1 << 3 | 2 << 6 | 5 << 9);
        assert_eq!(texels, [1, 2, 3, 0xFF]);
    }

    #[test]
    fn a_selector_of_zero_or_one_writes_that_constant() {
        let mut texels = [9, 8, 7, 6];
        swizzle_rgba8(&mut texels, 0 | 4 << 3 | 5 << 6 | 1 << 9);
        assert_eq!(texels, [9, 0, 0xFF, 8]);
    }

    #[test]
    fn a_selector_past_one_is_read_as_one() {
        let mut texels = [1, 2, 3, 4];
        swizzle_rgba8(&mut texels, 6 | 1 << 3 | 2 << 6 | 3 << 9);
        assert_eq!(texels, [0xFF, 2, 3, 4]);
    }

    #[test]
    fn a_partial_texel_at_the_end_is_left_alone() {
        let mut texels = [1, 2, 3, 4, 9, 9];
        swizzle_rgba8(&mut texels, 2 | 1 << 3 | 0 << 6 | 3 << 9);
        assert_eq!(texels, [3, 2, 1, 4, 9, 9]);
    }

    #[test]
    fn tight_float_rows_borrow_only_the_visible_texels() {
        let source = [7; 80];
        let texels = super::typed_face_texels(
            &source,
            (2, 2, 2),
            false,
            16,
            super::FORMAT_32_32_32_32_FLOAT,
        );
        assert_eq!(texels.as_ptr(), source.as_ptr());
        assert_eq!(&*texels, &source[..64]);
    }

    #[test]
    fn tight_rgb_rows_still_need_a_fourth_component() {
        let rgb =
            super::typed_face_texels(&[0; 12], (1, 1, 1), false, 12, super::FORMAT_32_32_32_FLOAT);
        assert_eq!(&rgb[12..], &1.0f32.to_le_bytes());
    }

    #[test]
    fn a_24_8_float_texture_is_sampled_as_its_float_depth() {
        // E4M20 0.5 with stencil A5, then 0.25 with stencil 5A and optional padding.
        let words = [0xE000_00A5u32, 0xD000_005A, 0xFFFF_FFFF];
        let source: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        for pitch in [2, 3] {
            let face = |format| super::typed_face_texels(&source, (2, 1, pitch), false, 4, format);
            let texels = face(super::FORMAT_24_8_FLOAT);
            let depths: Vec<f32> = texels
                .chunks_exact(4)
                .map(|t| f32::from_le_bytes(t.try_into().unwrap()))
                .collect();
            assert_eq!(depths, [0.5, 0.25]);
            assert_eq!(&*face(super::FORMAT_32_FLOAT), &source[..8]);
        }
    }

    #[test]
    fn linear_texels_skip_the_pitch_padding() {
        // Pitch of 4 texels, width 2, two bytes each. The row's last two texels are padding.
        let source = [1, 2, 3, 4, 9, 9, 9, 9, 5, 6, 7, 8, 9, 9, 9, 9];
        let texels = gather_linear_texels(&source, 2, 2, 4, false, 2);
        assert_eq!(texels, [1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn a_tiled_volume_comes_out_x_then_y_then_z() {
        let (width, height, depth) = (2, 2, 2);
        let mut source = vec![0u8; 1024 * 4];
        for i in 0..1024 {
            source[i * 4..i * 4 + 4].copy_from_slice(&(i as u32).to_le_bytes());
        }
        let mut dst = vec![0u8; 8 * 4];
        untile_volume(&source, width, height, depth, &mut dst);
        // (0, 0, 0) is the first linear texel. (0, 1, 0) is tiled at bit y0, four texels in.
        assert_eq!(&dst[0..4], &source[0..4]);
        assert_eq!(&dst[8..12], &source[16..20]);
        let mut out = 0;
        for z in 0..depth {
            for y in 0..height {
                for x in 0..width {
                    let at = frey_gpu::tiling::tiled_volume_offset_32(x, y, z) as usize * 4;
                    assert_eq!(&dst[out..out + 4], &source[at..at + 4]);
                    out += 4;
                }
            }
        }
    }

    /// `words[3]` leaves the mip filter off base-only, so the chain follows the size. `words[4]`
    /// asks for every level the size can hold.
    fn mip_words(packed: bool, tiled: bool) -> [u32; 6] {
        let mut words = [0u32; 6];
        if tiled {
            words[0] = 1 << 31;
        }
        words[4] = 15 << 6;
        if packed {
            words[5] = PACKED_MIPS;
        }
        words
    }

    #[test]
    fn a_missing_mip_address_reads_no_levels() {
        let words = mip_words(false, false);
        let chain = native_mip_chain(&words, 64, 64, 8, false, 0);
        assert!(chain.mips.is_empty());
        assert_eq!(chain.mip_read_bytes, 0);
    }

    #[test]
    fn a_base_in_the_packed_tail_reads_no_levels() {
        let words = mip_words(true, true);
        let chain = native_mip_chain(&words, 16, 16, 8, true, 0x1000);
        assert!(chain.mips.is_empty());
        assert_eq!(chain.mip_read_bytes, 0);
    }

    #[test]
    fn a_packed_chain_stops_when_a_side_reaches_16() {
        let words = mip_words(true, false);
        let chain = native_mip_chain(&words, 64, 64, 8, false, 0x1000);
        assert_eq!(chain.mips, [(32, 32, 0)]);
    }

    #[test]
    fn the_first_full_level_is_dense_and_the_rest_are_sparse() {
        let words = mip_words(false, false);
        let chain = native_mip_chain(&words, 256, 256, 8, false, 0x1000);
        let widths: Vec<u32> = chain.mips.iter().map(|level| level.0).collect();
        assert_eq!(widths, [128, 64, 32, 16, 8, 4, 2, 1]);
        let dense = crate::mip_check::level_bytes(128, 128, 8);
        assert_eq!(chain.mips[0].2, 0);
        assert_eq!(chain.mips[1].2, dense);
        assert_eq!(chain.full_mip_bytes, dense);
        assert_eq!(chain.sparse_mip_levels.len(), 7);
        assert!(chain.mip_read_bytes > dense);
        assert_eq!(chain.sparse_mip_levels[0].offset, 0);
    }

    #[test]
    fn upload_rooms_align_each_span_and_place_mip_blocks_after_the_base() {
        let rooms = native_rooms(64, 64, 64, 64, 8, &[(32, 32, 0)]);
        assert_eq!(rooms.source_room, 256);
        assert_eq!(rooms.mips_room, 256);
        // 16×16 blocks of 8 bytes, then the 32×32 level's 8×8 blocks.
        assert_eq!(rooms.mip_blocks, [2048]);
        assert_eq!(rooms.bytes, 256 + 256 + 2048 + 512);
        assert_eq!(rooms.blocks_at(4096), 4096 + 256 + 256);
    }

    #[test]
    fn a_short_level_rounds_its_blocks_up_to_256_bytes() {
        let rooms = native_rooms(256, 0, 8, 8, 8, &[]);
        assert!(rooms.mip_blocks.is_empty());
        // 2×2 blocks of 8 bytes is 32, kept as 256.
        assert_eq!(rooms.bytes, 256 + 256);
    }

    #[test]
    fn decode_passes_keep_the_base_tail_and_read_mips_from_their_place() {
        let mips = [(32, 32, 16)];
        let rooms = native_rooms(64, 64, 64, 64, 8, &mips);
        let passes = native_decode_passes(
            4096,
            &rooms,
            NativeLevel {
                width: 64,
                height: 64,
                blocks_x: 16,
                blocks_y: 16,
                pitch_blocks: 32,
                tail: (4, 8),
                read_bytes: 64,
                format: 0xC,
                tiled: true,
                endian: 2,
            },
            &mips,
            64,
        );
        assert_eq!(passes.len(), 2);
        let base = passes[0];
        assert_eq!(base.source_word, 4096 / 4);
        assert_eq!(base.target_word, (rooms.blocks_at(4096) / 4) as u32);
        assert_eq!(base.tail, (4, 8));
        assert_eq!(base.words, 16);
        assert_eq!(base.output, crate::texture_decode::Output::Blocks);
        assert!(base.tiled);
        assert_eq!(base.endian, 2);
        let mip = passes[1];
        assert_eq!(mip.source_word, (4096 + 256 + 16) / 4);
        assert_eq!(mip.target_word, ((rooms.blocks_at(4096) + 2048) / 4) as u32);
        assert_eq!((mip.blocks_x, mip.blocks_y), (8, 8));
        assert_eq!(mip.tail, (0, 0));
        assert_eq!(mip.pitch_blocks, crate::mip_check::place_blocks(32));
        assert_eq!(mip.words, (64 - 16) / 4);
        assert_eq!(mip.format, 0xC);
    }

    #[test]
    fn copy_regions_land_on_the_same_blocks_the_decode_writes() {
        let mips = [(32, 32, 16)];
        let rooms = native_rooms(64, 64, 64, 64, 8, &mips);
        let blocks_at = rooms.blocks_at(4096);
        let regions = native_copy_regions(blocks_at, 64, 64, &rooms.mip_blocks, &mips);
        let passes = native_decode_passes(
            4096,
            &rooms,
            NativeLevel {
                width: 64,
                height: 64,
                blocks_x: 16,
                blocks_y: 16,
                pitch_blocks: 32,
                tail: (0, 0),
                read_bytes: 64,
                format: 0,
                tiled: false,
                endian: 0,
            },
            &mips,
            64,
        );
        assert_eq!(regions.len(), passes.len());
        assert_eq!(regions[0].buffer_offset, blocks_at);
        assert_eq!(regions[0].image_extent.width, 64);
        assert_eq!(regions[0].image_subresource.mip_level, 0);
        assert_eq!(regions[1].image_extent.height, 32);
        assert_eq!(regions[1].image_subresource.mip_level, 1);
        assert_eq!(regions[1].buffer_offset, u64::from(passes[1].target_word) * 4);
    }

    #[test]
    fn a_full_base_level_is_read_whole() {
        let words = [0u32; 6];
        let read = native_base_read(&words, (128, 128), (32, 32), 32, 8, false, 4096);
        assert_eq!(read.tail, (0, 0));
        assert!(read.sparse.is_none());
        assert_eq!(read.read_bytes, 4096);
    }

    #[test]
    fn a_sparse_base_watches_its_used_blocks() {
        let words = [0u32; 6];
        let read = native_base_read(&words, (64, 64), (16, 16), 32, 8, false, 100_000);
        let level = read.sparse.expect("a short base is sparse");
        assert_eq!((level.blocks_x, level.blocks_y, level.pitch_blocks), (16, 16, 32));
        assert!(!level.tiled);
        let used = crate::sparse_texture::level_used_end(&level).next_multiple_of(4);
        assert_eq!(read.read_bytes, used);
        let capped = native_base_read(&words, (64, 64), (16, 16), 32, 8, false, 16);
        assert_eq!(capped.read_bytes, 16);
    }

    #[test]
    fn a_packed_tail_base_starts_at_its_tile_corner() {
        let mut words = [0u32; 6];
        words[0] = 1 << 31;
        words[5] = PACKED_MIPS;
        let read = native_base_read(&words, (8, 32), (2, 8), 32, 8, true, 4096);
        assert_eq!(read.tail, (4, 0));
        let level = read.sparse.expect("a tail corner is sparse");
        assert_eq!((level.tail_x, level.tail_y), (4, 0));
        assert!(level.tiled);
    }
}
