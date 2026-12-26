// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Compressed textures (DXT1, DXT2_3, DXT4_5, DXN, CTX1) decoded on the GPU by a compute pass instead of on
//! the GPU thread's CPU: the CPU copies the texture's bytes as the guest holds them (8 times
//! fewer than the RGBA texels); the pass swaps their endianness, untiles and decodes them into
//! the upload buffer, where `VulkanRenderer::texture` copies the texels into the image as before
//! (mip levels made from them as before).
//!
//! On Adreno 830 the CPU decode was 99–103 ms of 174–190 ms of uploads (GoW start.rec), and
//! copying the 163 MiB of RGBA another 50 ms. Env FREY_CPU_TEXTURE_DECODE=1 decodes on the CPU.

use crate::buffer_compute::Region;
use ash::vk;

use frey_gpu::compressed::{
    FORMAT_CTX1, FORMAT_DXN, FORMAT_DXT1, FORMAT_DXT2_3, FORMAT_DXT4_5, FORMAT_DXT5A,
};

const SPIRV: &[u8] = include_bytes!("texture_decode/decode.spv");

/// What a pass does (`decode.comp` MODE_*)
const MODE_RGBA8: u32 = 0;
const MODE_BLOCKS: u32 = 1;
const MODE_SNORM16: u32 = 2;
const MODE_WORDS: u32 = 3;
const MODE_TILED_RGBA8: u32 = 4;
/// Work groups per dimension every Vulkan device takes (maxComputeWorkGroupCount)
const MAX_GROUPS: u32 = 65535;
/// Buffer combinations: each upload slot and the vertex cache, with every window of guest RAM
const MAX_SETS: u32 = 256;
/// Invocations of a work group: one block each (`decode.comp`)
const GROUP: u32 = 64;

pub(crate) struct TextureDecoder(crate::buffer_compute::BufferCompute<2>);

/// What the compute pass writes. For biased channels the image view applies
/// the fetch swizzle after conversion, as it does on the CPU path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Output {
    Blocks,
    Vertex,
    Words { log_words: u32 },
    TiledRgba8 { swizzle: u32 },
    Rgba8 { swizzle: u32 },
    Snorm16 { signs: u32 },
}

/// One decode pass: word offsets in the upload buffer and the level's size (`decode.comp`)
#[derive(Clone, Copy)]
pub(crate) struct Pass {
    /// Cube faces are padded in guest memory and packed in RGBA output.
    pub cube_stride_words: Option<u32>,
    pub source_word: u32,
    pub target_word: u32,
    pub blocks_x: u32,
    pub blocks_y: u32,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub output: Output,
    pub tiled: bool,
    pub tail: (u32, u32),
    pub pitch_blocks: u32,
    pub endian: u32,
    /// Words of the texture's bytes from `source_word`
    pub words: u32,
}

impl Pass {
    fn surfaces(self) -> impl Iterator<Item = Self> {
        let faces = if self.cube_stride_words.is_some() {
            crate::context::CUBE_FACES
        } else {
            1
        };
        (0..faces).map(move |face| {
            let skip = face * self.cube_stride_words.unwrap_or_default();
            Self {
                source_word: self.source_word + skip,
                target_word: self.target_word + face * self.width * self.height,
                words: self.words.saturating_sub(skip),
                cube_stride_words: None,
                ..self
            }
        })
    }
}

/// Bytes of the push constants (`decode.comp`)
const PUSH_BYTES: u32 = 15 * 4;

impl TextureDecoder {
    /// Whether textures of `format` are decoded here
    pub(crate) fn decodes(format: u32) -> bool {
        matches!(
            format,
            FORMAT_DXT1 | FORMAT_DXT2_3 | FORMAT_DXT4_5 | FORMAT_DXN | FORMAT_CTX1
        )
    }

    /// None when FREY_CPU_TEXTURE_DECODE=1 or the pass cannot be made
    pub(crate) fn new(device: &ash::Device, cache: vk::PipelineCache) -> Option<Self> {
        if std::env::var_os("FREY_CPU_TEXTURE_DECODE").is_some_and(|v| v == "1") {
            return None;
        }
        crate::buffer_compute::BufferCompute::with_sets(device, cache, SPIRV, PUSH_BYTES, MAX_SETS)
            .map(Self)
    }

    /// Encodes a Pass into its 15-word (60-byte) push-constant payload on the stack.
    fn push_bytes(pass: Pass) -> [u8; PUSH_BYTES as usize] {
        // In blocks_only mode (MODE_BLOCKS), the shader only distinguishes
        // 8-byte blocks (p.format == FORMAT_DXT1) from 16-byte blocks (all other formats).
        let (mode, channels) = match pass.output {
            Output::Rgba8 { swizzle } => (MODE_RGBA8, swizzle),
            Output::Blocks => (MODE_BLOCKS, 0),
            Output::Vertex => (MODE_WORDS, 0),
            Output::TiledRgba8 { swizzle } => (MODE_TILED_RGBA8, swizzle),
            Output::Words { log_words } => (MODE_WORDS, log_words),
            Output::Snorm16 { signs } => (MODE_SNORM16, signs),
        };
        let shader_format = if pass.output == Output::Blocks && pass.format == FORMAT_DXT5A {
            FORMAT_DXT1
        } else {
            pass.format
        };
        let push: [u32; 15] = [
            pass.source_word,
            pass.target_word,
            pass.blocks_x,
            pass.blocks_y,
            pass.width,
            pass.height,
            shader_format,
            channels,
            pass.tiled as u32,
            pass.tail.0,
            pass.tail.1,
            pass.pitch_blocks,
            pass.endian,
            pass.words,
            mode,
        ];
        let mut bytes = [0u8; PUSH_BYTES as usize];
        for (dst, word) in bytes.chunks_exact_mut(4).zip(push) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    /// What the recording thread needs to record `pass` over `buffer`: the decode, then its
    /// texels made visible to the copy into the image
    pub(crate) fn prepare(
        &mut self,
        device: &ash::Device,
        buffer: vk::Buffer,
        pass: Pass,
    ) -> Option<impl FnOnce(&ash::Device, vk::CommandBuffer) + Send + 'static> {
        self.prepare_batch(device, buffer, [pass])
    }

    /// Batches multiple decode passes over the same `buffer` with a single pipeline/descriptor
    /// bind and a single COMPUTE_SHADER → TRANSFER barrier at the end.
    pub(crate) fn prepare_batch(
        &mut self,
        device: &ash::Device,
        buffer: vk::Buffer,
        passes: impl AsRef<[Pass]> + Send + 'static,
    ) -> Option<impl FnOnce(&ash::Device, vk::CommandBuffer) + Send + 'static> {
        let start = passes.as_ref().first()?.source_word;
        let binding = self.0.bindings(device, [Region::whole(buffer); 2])?;
        Some(Self::commands(binding, passes, start))
    }

    /// Both descriptor sets must be ready before pinning can commit. No
    /// descriptor is modified while a submission might still be reading it.
    pub(crate) fn guest_pass(
        &mut self,
        device: &ash::Device,
        buffer: vk::Buffer,
        target: vk::Buffer,
        guest: Region,
        address: u32,
        passes: impl AsRef<[Pass]> + Send + 'static,
    ) -> Option<impl FnOnce(&mut crate::recorder::Recorder, bool) + Send + 'static> {
        let target = Region::whole(target);
        let staged = self.0.bindings(device, [target, Region::whole(buffer)])?;
        let shared = self.0.bindings(device, [target, guest])?;
        let staging_word = passes.as_ref().first()?.source_word;
        let guest_word = ((u64::from(address) - guest.offset) / 4) as u32;
        Some(move |rec: &mut crate::recorder::Recorder, direct| {
            let (binding, start) = if direct {
                (shared, guest_word)
            } else {
                (staged, staging_word)
            };
            rec.early_commands(Self::commands(binding, passes, start));
        })
    }

    /// Keep offsets within one guest mip chain when its backing changes.
    fn commands(
        binding: crate::buffer_compute::Binding,
        passes: impl AsRef<[Pass]> + Send + 'static,
        start: u32,
    ) -> impl FnOnce(&ash::Device, vk::CommandBuffer) + Send + 'static {
        move |device: &ash::Device, command: vk::CommandBuffer| {
            let passes = passes.as_ref();
            let first = passes[0];
            let vertex = first.output == Output::Vertex;
            let (stage, access) = if vertex {
                (
                    vk::PipelineStageFlags::VERTEX_SHADER,
                    vk::AccessFlags::SHADER_READ,
                )
            } else {
                (
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_READ,
                )
            };
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(access);
            // SAFETY: outside any rendering pass; the buffer lives until the submission ends;
            // each pass writes to a disjoint target region in `buffer`
            unsafe {
                let layout = binding.bind(device, command);
                for mut pass in passes.iter().copied().flat_map(Pass::surfaces) {
                    pass.source_word = start + (pass.source_word - first.source_word);
                    let bytes = Self::push_bytes(pass);
                    let groups = (pass.blocks_x * pass.blocks_y).div_ceil(GROUP);
                    device.cmd_push_constants(
                        command,
                        layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        &bytes,
                    );
                    let rows = groups.div_ceil(MAX_GROUPS).max(1);
                    device.cmd_dispatch(command, groups.div_ceil(rows), rows, 1);
                }
                device.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    stage,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }
        }
    }

    pub(crate) fn destroy(&self, device: &ash::Device) {
        self.0.destroy(device);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Context;

    #[test]
    #[ignore = "requires an available headless Vulkan device with compute"]
    fn compute_decoder_uploads_a_solid_bc1_block() {
        check_decode(
            FORMAT_DXT1,
            Output::Rgba8 { swizzle: 0x688 },
            &[0, 0xf8, 0, 0, 0, 0, 0, 0],
            &[255, 0, 0, 255].repeat(16),
        );
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device with compute"]
    fn dxn_decodes_two_independent_channels() {
        let block = [
            220, 20, 0x88, 0xc6, 0xfa, 0x88, 0xc6, 0xfa, 10, 180, 0x77, 0x39, 5, 0x77, 0x39, 5,
        ];
        let expected = frey_gpu::compressed::decode_block(FORMAT_DXN, &block);
        check_decode(
            FORMAT_DXN,
            Output::Rgba8 { swizzle: 0x688 },
            &block,
            expected.as_flattened(),
        );
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device with compute"]
    fn biased_blocks_match_cpu_before_swizzle_and_filtering() {
        use crate::texture_sign::{convert_blocks, signs};
        use frey_gpu::compressed::{block_bytes, decode_block};
        for (format, field, bits) in [
            (FORMAT_DXT1, 0x0a, [8; 4]),
            (FORMAT_DXT2_3, 0xa2, [8; 4]),
            (FORMAT_DXT4_5, 0x88, [8; 4]),
            (FORMAT_DXN, 0x2a, [8, 8, 0, 0]),
            (FORMAT_CTX1, 0x0a, [8, 8, 0, 0]),
            (FORMAT_CTX1, 0xaa, [8, 8, 0, 0]),
        ] {
            let mut source = Vec::new();
            let mut texels = Vec::new();
            for byte in 0..=255u8 {
                // Vary endpoints and selectors, including transparent BC1. Select
                // the first BC3 alpha endpoint to cover all 256 conversion inputs.
                let mut block = [byte; 16];
                block[1] = !byte;
                block[2] = 0;
                block[3] = byte;
                block[8] = !byte;
                let data = &block[..block_bytes(format).unwrap() as usize];
                source.extend_from_slice(data);
                texels.extend(decode_block(format, data));
            }
            let mut expected = Vec::new();
            convert_blocks(&mut expected, &texels, bits, signs(field));
            check_decode(format, Output::Snorm16 { signs: field }, &source, &expected);
        }
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device with compute"]
    fn cube_faces_skip_guest_padding_and_pack_the_output() {
        let mut source = vec![0xab; 5 * 4096 + 8];
        let mut expected = Vec::new();
        for face in 0..6 {
            let block = [(face * 31) as u8, 0xf8, 0, 0, 0, 0, 0, 0];
            source[face * 4096..face * 4096 + 8].copy_from_slice(&block);
            expected.extend(frey_gpu::compressed::decode_block(FORMAT_DXT1, &block));
        }
        check_surfaces(
            FORMAT_DXT1,
            Output::Rgba8 { swizzle: 0x688 },
            &source,
            expected.as_flattened(),
            1,
            Some(1024),
        );
    }

    fn check_decode(format: u32, output: Output, source: &[u8], expected: &[u8]) {
        let blocks = source.len() as u32 / frey_gpu::compressed::block_bytes(format).unwrap();
        check_surfaces(format, output, source, expected, blocks, None);
    }

    fn check_surfaces(
        format: u32,
        output: Output,
        source: &[u8],
        expected: &[u8],
        blocks: u32,
        cube_stride_words: Option<u32>,
    ) {
        let source_bytes = source.len() as u64;
        let texel_bytes = expected.len() as u64;
        let context = Context::new().expect("headless Vulkan required");
        let mut decoder = TextureDecoder::new(context.vk(), vk::PipelineCache::null())
            .expect("texture compute pipeline required");
        let upload = context
            .buffer(
                source_bytes + texel_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                true,
            )
            .unwrap();
        let readback = context
            .buffer(texel_bytes, vk::BufferUsageFlags::TRANSFER_DST, true)
            .unwrap();
        // SAFETY: the coherent mapping is unused and covers the input and output.
        unsafe {
            std::slice::from_raw_parts_mut(upload.mapped.unwrap(), source.len())
                .copy_from_slice(source);
        }
        let decode = decoder
            .prepare(
                context.vk(),
                upload.buffer,
                Pass {
                    cube_stride_words,
                    source_word: 0,
                    target_word: (source_bytes / 4) as u32,
                    blocks_x: 1,
                    blocks_y: blocks,
                    width: 4,
                    height: 4 * blocks,
                    format,
                    output,
                    tiled: false,
                    tail: (0, 0),
                    pitch_blocks: 1,
                    endian: 0,
                    words: (source_bytes / 4) as u32,
                },
            )
            .expect("descriptor allocation");
        context
            .submit_and_wait(|device, command| {
                decode(device, command);
                let copy = vk::BufferCopy::default()
                    .src_offset(source_bytes)
                    .size(texel_bytes);
                let to_host = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                // SAFETY: decode's barrier makes the texels available to this transfer.
                unsafe {
                    device.cmd_copy_buffer(command, upload.buffer, readback.buffer, &[copy]);
                    device.cmd_pipeline_barrier(
                        command,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[to_host],
                        &[],
                        &[],
                    );
                }
            })
            .unwrap();
        // SAFETY: the transfer finished and the coherent buffer belongs to this test.
        let texels =
            unsafe { std::slice::from_raw_parts(readback.mapped.unwrap(), texel_bytes as usize) };
        assert_eq!(texels, expected);
        decoder.destroy(context.vk());
        context.destroy_buffer(&readback);
        context.destroy_buffer(&upload);
    }
}
