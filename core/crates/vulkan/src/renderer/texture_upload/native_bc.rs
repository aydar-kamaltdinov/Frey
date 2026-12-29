// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Native BC uploads. Dense levels can be read directly from guarded guest RAM.
//! Sparse levels share one staged copy between the CPU hash and GPU decode.

use super::*;
use crate::sparse_texture::{SparseLevel, SparseRange, SparseWatch};

/// Levels 1.. of a native BC texture: each level's size and where its bytes sit after
/// `MIP_ADDRESS`.
///
/// Dense levels, the ones that fill their aligned place, come first. The first level that
/// does not, and every level after it, is a sparse tail. A base already in the packed tail,
/// or a zero mip address, reads no further levels. Packed chains stop when a side is 16
/// texels or less.
struct MipChain {
    /// `(width, height, byte offset from MIP_ADDRESS)`.
    mips: Vec<(u32, u32, u32)>,
    full_mip_bytes: u32,
    sparse_mip_levels: Vec<SparseLevel>,
    sparse_mip_bytes: u32,
    mip_read_bytes: u32,
}

fn native_mip_chain(width: u32, height: u32, element: u32, tiled: bool, levels: u32) -> MipChain {
    let mut mips = Vec::with_capacity((levels - 1) as usize);
    let mut mip_bytes = 0u32;
    let mut full_mip_bytes = 0u32;
    let mut sparse_mip_levels = Vec::new();
    for (lw, lh) in bc::sizes(width, height, levels) {
        let (lbx, lby) = (lw.div_ceil(4), lh.div_ceil(4));
        let lpitch = bc::place_blocks(lw);
        let lbytes = bc::level_bytes(lw, lh, element);
        let dense = sparse_mip_levels.is_empty()
            && crate::sparse_texture::level_is_dense(lbx, lby, lpitch, (0, 0), tiled);
        mips.push((lw, lh, mip_bytes));
        if dense {
            full_mip_bytes += lbytes;
        } else {
            sparse_mip_levels.push(SparseLevel {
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
    MipChain {
        mips,
        full_mip_bytes,
        sparse_mip_levels,
        sparse_mip_bytes,
        mip_read_bytes: full_mip_bytes + sparse_mip_bytes,
    }
}

/// How much of the base level the decoder actually reads.
///
/// A level that fills its place is read whole. A level that does not, including a base
/// sitting in a packed-tail corner, is sparse: only its used blocks are watched.
struct BaseRead {
    /// Present when the base does not fill its aligned place.
    sparse: Option<SparseLevel>,
    /// Bytes to watch and copy: the used blocks when sparse, otherwise the whole level.
    read_bytes: u32,
}

fn block_base_read(
    tail: (u32, u32),
    blocks: (u32, u32),
    pitch_blocks: u32,
    element: u32,
    tiled: bool,
    bytes: u32,
) -> BaseRead {
    let dense =
        crate::sparse_texture::level_is_dense(blocks.0, blocks.1, pitch_blocks, tail, tiled);
    let sparse = (!dense).then_some(SparseLevel {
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
    BaseRead { sparse, read_bytes }
}

impl GuestContext<'_> {
    fn block_base(&self) -> BaseRead {
        let layout = &self.layout;
        block_base_read(
            layout.tail,
            (layout.blocks_x, layout.blocks_y),
            layout.pitch_blocks,
            layout.element,
            self.fetch.tiled,
            layout.bytes,
        )
    }

    /// A converted BC image generates its mips from the base. For a rewritten
    /// sub-tile image, compare just the blocks that feed the decoder. Bound
    /// the work to one tile and keep the first, possibly direct, read free.
    pub(super) fn staged_sparse_base(
        &self,
        source: &[u8],
        version: Option<u32>,
    ) -> Option<SparseRange> {
        let layout = &self.layout;
        if self.upload.reason != UploadReason::MemoryWritten
            || !matches!(layout.sign_conv, Some((_, true)))
            || !self.fetch.tiled
            || layout.bytes > tiling::TILE * tiling::TILE * layout.element
        {
            return None;
        }
        let level = self.block_base().sparse?;
        Some(SparseRange::new(
            self.address,
            layout.bytes,
            &[level],
            source,
            SparseWatch::Watched(version),
        ))
    }
}

/// Guest-byte rooms and decoded-block offsets of one native BC texture in the upload buffer.
///
/// The base's guest bytes come first, then the mip chain's, then each level's blocks in rows.
/// Each span is aligned to 256 bytes. `mip_blocks[n]` is the byte offset of mip n's blocks
/// from the base level's blocks.
struct Rooms {
    source_room: u64,
    mips_room: u64,
    mip_blocks: Vec<u64>,
    bytes: u64,
}

impl Rooms {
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
) -> Rooms {
    let level_blocks = |lw: u32, lh: u32| u64::from(lw.div_ceil(4) * lh.div_ceil(4) * element);
    let source_room = u64::from(base_read_bytes).next_multiple_of(256);
    let mips_room = u64::from(mip_read_bytes).next_multiple_of(256);
    let mut mip_blocks = Vec::with_capacity(mips.len());
    let mut blocks_total = level_blocks(width, height).next_multiple_of(256);
    for &(lw, lh, _) in mips {
        mip_blocks.push(blocks_total);
        blocks_total += level_blocks(lw, lh).next_multiple_of(256);
    }
    Rooms {
        source_room,
        mips_room,
        mip_blocks,
        bytes: source_room + mips_room + blocks_total,
    }
}

/// The base level a native decode reads, and the fetch the whole chain shares.
struct Level {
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
    rooms: &Rooms,
    level: Level,
    mips: &[(u32, u32, u32)],
    mip_read_bytes: u32,
) -> Vec<crate::texture_decode::Pass> {
    let Level {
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
        cube_stride_words: None,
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
            cube_stride_words: None,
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
            pitch_blocks: bc::place_blocks(lw),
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

/// Versions captured before copying. The layout used for the watch also bounds the read.
struct Watched<'a> {
    base: &'a BaseRead,
    direct_base: bool,
    direct_mip_bytes: u32,
    base_version: Option<u32>,
    chain: &'a MipChain,
    mip_address: u32,
    /// Absent for a dense chain. A watched sparse tail may itself have no version.
    sparse_mip_version: Option<Option<u32>>,
}

fn zeros(bytes: &[u8]) -> bool {
    bytes.iter().all(|&byte| byte == 0)
}

/// The same for bytes the GPU reads in place. It ends at the first byte written
fn guest_zeros(bus: &dyn GpuBus, address: u32, bytes: u32) -> bool {
    bus.physical_bytes(address, bytes as usize)
        .is_some_and(zeros)
}

impl VulkanRenderer {
    /// The deferred base delays the image copy until the dense levels are
    /// ready. Leave the sparse tail for the same CPU read used by its hash.
    fn borrow_dense_mips(
        &mut self,
        bus: &dyn GpuBus,
        address: u32,
        chain: &MipChain,
        passes: &mut Vec<crate::texture_decode::Pass>,
    ) -> u32 {
        if chain.full_mip_bytes == 0 {
            return 0;
        }
        let dense = chain.mips.len() - chain.sparse_mip_levels.len();
        let mut levels = passes[..dense].to_vec();
        // Each pass bounds reads by the bytes remaining in its own source.
        for level in &mut levels {
            level.words -= chain.sparse_mip_bytes / 4;
        }
        let Some(upload) = self.borrow_words(bus, address, levels) else {
            return 0;
        };
        self.slot.dma_uploads.push(upload);
        passes.drain(..dense);
        chain.full_mip_bytes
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
        guest: &GuestContext<'_>,
        base: u64,
        source_room: u64,
        watched: Watched<'_>,
    ) -> (Option<SparseRange>, Option<SparseRange>) {
        let address = guest.address;
        let (width, height, format) = (guest.layout.width, guest.layout.height, guest.fetch.format);
        let base_bytes = watched.base.read_bytes;
        let prefix = watched.direct_mip_bytes;
        let mip_bytes = watched.chain.mip_read_bytes - prefix;
        let mip_address = watched.mip_address + prefix;
        let mip_offset = (base + source_room + u64::from(prefix)) as usize;
        let mapped = self.slot.upload.mapped().expect("mapped");
        let began = now_nanos();
        // SAFETY: `base` and the mip room after it lie in the reserved upload mapping. The GPU
        // reads those bytes after this submission.
        unsafe {
            if !watched.direct_base {
                bus.read_bytes(
                    address,
                    std::slice::from_raw_parts_mut(mapped.add(base as usize), base_bytes as usize),
                );
            }
            if mip_bytes > 0 {
                bus.read_bytes(
                    mip_address,
                    std::slice::from_raw_parts_mut(mapped.add(mip_offset), mip_bytes as usize),
                );
            }
        }
        let copied = now_nanos();
        self.frame_costs.uploads.read += copied - began;
        let sparse_base = if watched.direct_base {
            if guest_zeros(bus, address, base_bytes) {
                self.note_zero_base(guest, base_bytes);
            }
            None
        } else {
            // SAFETY: the base was just copied into the reserved upload space.
            let base_read = unsafe {
                std::slice::from_raw_parts(mapped.add(base as usize), base_bytes as usize)
            };
            if zeros(base_read) {
                self.note_zero_base(guest, base_bytes);
            }
            watched.base.sparse.map(|level| {
                SparseRange::new(
                    address,
                    base_bytes,
                    &[level],
                    base_read,
                    SparseWatch::Watched(watched.base_version),
                )
            })
        };
        let mut tail_zeros = true;
        let sparse_mips = if mip_bytes > 0 {
            // SAFETY: the levels were just copied into the reserved upload space.
            let levels_read =
                unsafe { std::slice::from_raw_parts(mapped.add(mip_offset), mip_bytes as usize) };
            tail_zeros = zeros(levels_read);
            watched.sparse_mip_version.map(|version| {
                let full_mip_bytes = watched.chain.full_mip_bytes - prefix;
                let tail_slice = &levels_read[full_mip_bytes as usize..];
                SparseRange::new(
                    mip_address + full_mip_bytes,
                    watched.chain.sparse_mip_bytes,
                    &watched.chain.sparse_mip_levels,
                    tail_slice,
                    SparseWatch::Watched(version),
                )
            })
        } else {
            None
        };
        let all_bytes = watched.chain.mip_read_bytes;
        if all_bytes > 0
            && tail_zeros
            && (prefix == 0 || guest_zeros(bus, watched.mip_address, prefix))
        {
            let at = watched.mip_address;
            self.ignored_note(&format!(
                "texture {address:08X} {width}x{height} format {format}: its mip levels at {at:08X} ({all_bytes} bytes) are all zero"
            ));
        }
        self.frame_costs.uploads.prepare += now_nanos() - copied;
        (sparse_base, sparse_mips)
    }

    fn note_zero_base(&mut self, guest: &GuestContext<'_>, bytes: u32) {
        let (address, format) = (guest.address, guest.fetch.format);
        let (width, height) = (guest.layout.width, guest.layout.height);
        self.ignored_note(&format!(
            "texture {address:08X} {width}x{height} format {format}: its base level ({bytes} bytes) is all zero"
        ));
    }

    /// A DXT texture as a native BC image (`native_compressed`) with the guest's own mip levels:
    /// SQ_TEX_5 MIP_ADDRESS holds level 1, levels follow each in a place of power-of-two block
    /// rows and columns (at least 32) aligned to 4 KiB (`mip_check`, checked on GoW and Forza:
    /// FREY_CHECK_MIPS); levels from the packed tail on (smaller side 16 texels and less) are not
    /// read, the image stops before them. The blocks are swapped and untiled by the compute pass
    /// (`texture_decode`, blocks only) and copied into their levels.
    pub(super) fn texture_native(
        &mut self,
        bus: &mut dyn GpuBus,
        guest: &GuestContext<'_>,
        format: vk::Format,
    ) -> Result<SampledView, String> {
        let (address, fetch) = (guest.address, guest.fetch);
        let GuestLayout {
            pitch_blocks,
            blocks_x,
            blocks_y,
            element,
            width,
            height,
            swizzle,
            bytes,
            ..
        } = guest.layout;
        let key = guest.upload.key;
        let began = crate::frame_costs::now_nanos();
        let base_read = guest.block_base();
        let base_read_bytes = base_read.read_bytes;
        // A resolve in the unused suffix can stay on the GPU. Use the same
        // prefix for readback, the page watch and the staged copy.
        self.materialize_texture_source(bus, address, base_read_bytes);
        // Levels read: the base, then the guest's levels until the packed tail
        let mip_address = guest.layout.mips.address;
        let levels = guest.layout.mips.levels;
        let watch = now_nanos();
        let base_version = Self::version_then_watch(bus, address, base_read_bytes);
        self.frame_costs.uploads.watch += now_nanos() - watch;
        self.watched_version = base_version;
        let chain = native_mip_chain(width, height, element, fetch.tiled, levels);
        let mip_read_bytes = chain.mip_read_bytes;
        let full_mip_bytes = chain.full_mip_bytes;
        let sparse_mip_bytes = chain.sparse_mip_bytes;
        self.materialize_texture_source(bus, mip_address, mip_read_bytes);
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
        let fresh = guest.upload.needs_image()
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
            &chain.mips,
        );
        let base = self.reserve(rooms.bytes)?;
        let mut passes = native_decode_passes(
            base,
            &rooms,
            Level {
                width,
                height,
                blocks_x,
                blocks_y,
                pitch_blocks,
                tail: guest.layout.tail,
                read_bytes: base_read_bytes,
                format: fetch.format,
                tiled: fetch.tiled,
                endian: fetch.endian,
            },
            &chain.mips,
            mip_read_bytes,
        );
        // A sparse range needs the exact same bytes for its CPU hash and
        // the GPU decode. Dense bases only need a version and a read guard.
        let dma = if early && base_read.sparse.is_none() && base_read_bytes % 4 == 0 {
            self.borrow_words(bus, address, [passes[0]])
        } else {
            None
        };
        let direct_mip_bytes = if dma.is_some() {
            passes.remove(0);
            self.borrow_dense_mips(bus, mip_address, &chain, &mut passes)
        } else {
            0
        };
        let (sparse_base, sparse_mips) = self.read_native_guest(
            bus,
            guest,
            base,
            rooms.source_room,
            Watched {
                base: &base_read,
                direct_base: dma.is_some(),
                direct_mip_bytes,
                base_version,
                chain: &chain,
                mip_address,
                sparse_mip_version,
            },
        );
        let prepare = now_nanos();
        if !passes.is_empty() {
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
        }
        let image_began = crate::frame_costs::now_nanos();
        self.texture_phases[2] += image_began - began;
        self.frame_costs.uploads.prepare += image_began - prepare;
        if fresh {
            let replicate = fetch.format == frey_gpu::compressed::FORMAT_DXT5A;
            // The cache tracks the full layout. Its diagnostic hash also
            // describes a whole base, so omit it if padding may be GPU-owned.
            let content = if base_read_bytes == bytes {
                bus.physical_bytes(key.0, bytes as usize).map(bytes_hash)
            } else {
                None
            };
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
            &chain.mips,
        );
        let view = self.commit_texture_upload(
            &key,
            fresh,
            early,
            regions,
            false,
            dma.map(ImageRead::Compute),
        );
        self.native_textures += 1;
        Ok(view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::writeback::PAGE_SIZE;
    use frey_gpu::replay::ReplayBus;

    const BASE: u32 = 0x10000;
    // Linear BC1, 128 x 4 texels at a pitch of 4096 texels. The one
    // block row occupies 256 bytes of a two-page allocation.
    const PADDED_BC1: [u32; 6] = [
        FETCH_TYPE_TEXTURE | (128 << 22),
        BASE | frey_gpu::compressed::FORMAT_DXT1,
        127 | (3 << 13),
        0x688 << 1,
        0,
        TEXTURE_DIMENSION_2D << 9,
    ];

    #[test]
    fn sparse_base_ignores_gpu_owned_padding_but_tracks_the_last_block() {
        let fetch = FetchConstant::decode(&PADDED_BC1);
        let bytes = texture_source_face_bytes(&fetch, 4, 8, 0) as u32;
        assert_eq!(bytes, 2 * PAGE_SIZE);
        let base = block_base_read((0, 0), (32, 1), fetch.pitch / 4, 8, fetch.tiled, bytes);
        assert_eq!(base.read_bytes, 256);
        let mut bus = ReplayBus::with_gpu_ownership();
        bus.protect_gpu_read(BASE + PAGE_SIZE, PAGE_SIZE);
        let version = VulkanRenderer::version_then_watch(&mut bus, BASE, base.read_bytes);
        let mut cached = SparseRange::new(
            BASE,
            base.read_bytes,
            &[base.sparse.unwrap()],
            &[0; 256],
            SparseWatch::Watched(version),
        );
        let mut scratch = Vec::new();
        assert!(!cached.is_dirty(&mut bus, &TextureFlushes::default(), &mut scratch));
        bus.write_physical(BASE + base.read_bytes - 4, 1);
        assert!(cached.is_dirty(&mut bus, &TextureFlushes::default(), &mut scratch));
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device with native BC1"]
    fn native_bc_leaves_padding_protected_until_a_full_layout_upload() {
        let mut bus = ReplayBus::with_gpu_ownership();
        bus.write_physical(BASE, 0x1111_1111);
        bus.protect_gpu_read(BASE, 2 * PAGE_SIZE);
        let mut renderer = VulkanRenderer::new().unwrap();
        let upload = |renderer: &mut VulkanRenderer, bus: &mut dyn GpuBus, words: [u32; 6]| {
            let fetch = FetchConstant::decode(&words);
            renderer
                .upload_guest_texture(bus, words, fetch, BASE, TEXTURE_DIMENSION_2D)
                .unwrap();
        };
        for _ in 0..2 {
            upload(&mut renderer, &mut bus, PADDED_BC1);
            assert!(!bus.has_gpu_read(BASE, PAGE_SIZE));
            assert!(bus.has_gpu_read(BASE + PAGE_SIZE, PAGE_SIZE));
            assert_eq!(renderer.native_textures, 1);
        }
        // Biased components force conversion, which reads the full pitch.
        let mut biased = PADDED_BC1;
        biased[0] |= 0x0A << 2;
        upload(&mut renderer, &mut bus, biased);
        assert!(!bus.has_gpu_read(BASE, 2 * PAGE_SIZE));
        renderer.finish().unwrap();
    }

    fn square_chain(size: u32, mip_word: u32, tiled: bool) -> MipChain {
        let mut words = [0; 6];
        words[4] = 15 << 6; // Request every level the size can hold.
        words[5] = mip_word;
        let mips = TextureMips::native(&words, size, size);
        native_mip_chain(size, size, 8, tiled, mips.levels)
    }

    #[test]
    fn a_missing_mip_address_reads_no_levels() {
        let chain = square_chain(64, 0, false);
        assert!(chain.mips.is_empty());
        assert_eq!(chain.mip_read_bytes, 0);
    }

    #[test]
    fn a_base_in_the_packed_tail_reads_no_levels() {
        let chain = square_chain(16, 0x1000 | PACKED_MIPS, true);
        assert!(chain.mips.is_empty());
        assert_eq!(chain.mip_read_bytes, 0);
    }

    #[test]
    fn a_packed_chain_stops_when_a_side_reaches_16() {
        let chain = square_chain(64, 0x1000 | PACKED_MIPS, false);
        assert_eq!(chain.mips, [(32, 32, 0)]);
    }

    #[test]
    fn the_first_full_level_is_dense_and_the_rest_are_sparse() {
        let chain = square_chain(256, 0x1000, false);
        let widths: Vec<u32> = chain.mips.iter().map(|level| level.0).collect();
        assert_eq!(widths, [128, 64, 32, 16, 8, 4, 2, 1]);
        let dense = bc::level_bytes(128, 128, 8);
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
            Level {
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
        assert_eq!(mip.pitch_blocks, bc::place_blocks(32));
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
            Level {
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
        assert_eq!(
            regions[1].buffer_offset,
            u64::from(passes[1].target_word) * 4
        );
    }

    #[test]
    fn a_full_base_level_is_read_whole() {
        let read = block_base_read((0, 0), (32, 32), 32, 8, false, 4096);
        assert!(read.sparse.is_none());
        assert_eq!(read.read_bytes, 4096);
    }

    #[test]
    fn a_sparse_base_watches_its_used_blocks() {
        let read = block_base_read((0, 0), (16, 16), 32, 8, false, 100_000);
        let level = read.sparse.expect("a short base is sparse");
        assert_eq!(
            (level.blocks_x, level.blocks_y, level.pitch_blocks),
            (16, 16, 32)
        );
        assert!(!level.tiled);
        let used = crate::sparse_texture::level_used_end(&level).next_multiple_of(4);
        assert_eq!(read.read_bytes, used);
        let capped = block_base_read((0, 0), (16, 16), 32, 8, false, 16);
        assert_eq!(capped.read_bytes, 16);
    }

    #[test]
    fn a_packed_tail_base_starts_at_its_tile_corner() {
        let read = block_base_read((4, 0), (2, 8), 32, 8, true, 4096);
        let level = read.sparse.expect("a tail corner is sparse");
        assert_eq!((level.tail_x, level.tail_y), (4, 0));
        assert!(level.tiled);
    }
}
