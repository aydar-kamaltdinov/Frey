// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The GPU loads against `frey_gpu::edram` and `frey_gpu::edram::format`: each case fills a
//! source image, loads a destination from it and compares every pixel with what the address
//! and bit functions give.

use ash::vk;

use frey_gpu::edram::format::{ColorFormat, DepthFormat};
use frey_gpu::edram::tiles::Planes;
use frey_gpu::edram::{SampleSize, Samples, Surface, TILE_ROWS};

use super::{EdramTransfer, Reading, Source};
use crate::context::{image_barrier, layers, range, Context, Image};
use crate::xenos_formats::{DEPTH_FORMAT, DEPTH_LAYOUT, DEPTH_STENCIL};

/// Rows of every test image: two rows of tiles
const ROWS: u32 = 2 * TILE_ROWS;
const DEPTH: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;
const STENCIL: vk::ImageAspectFlags = vk::ImageAspectFlags::STENCIL;

fn colour_usage() -> vk::ImageUsageFlags {
    vk::ImageUsageFlags::TRANSFER_DST
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::COLOR_ATTACHMENT
}

fn depth_usage() -> vk::ImageUsageFlags {
    vk::ImageUsageFlags::TRANSFER_DST
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
}

fn surface(base: u32, pitch: u32, size: SampleSize, depth: bool) -> Surface {
    Surface {
        base,
        pitch,
        samples: Samples::One,
        size,
        depth,
    }
}

/// A view of one aspect of `image`
fn aspect_view(context: &Context, image: &Image, aspect: vk::ImageAspectFlags) -> vk::ImageView {
    // SAFETY: a view of a live image; destroyed by the test
    unsafe {
        context
            .vk()
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(image.format)
                    .subresource_range(range(aspect)),
                None,
            )
            .unwrap()
    }
}

/// Writes `bytes` into `aspect` of `image` (in `layout`, left in it)
fn upload(
    context: &Context,
    image: &Image,
    aspect: vk::ImageAspectFlags,
    layout: vk::ImageLayout,
    bytes: &[u8],
) {
    let staging = context
        .buffer(bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, true)
        .unwrap();
    // SAFETY: the mapping holds `bytes.len()` bytes
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.mapped.unwrap(), bytes.len());
    }
    context
        .submit_and_wait(|device, command| {
            use vk::ImageLayout as L;
            image_barrier(
                device,
                command,
                image.image,
                image.aspect,
                layout,
                L::TRANSFER_DST_OPTIMAL,
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(layers(aspect))
                .image_extent(vk::Extent3D {
                    width: image.width,
                    height: image.height,
                    depth: 1,
                });
            // SAFETY: the image is a transfer destination, the buffer holds the aspect
            unsafe {
                device.cmd_copy_buffer_to_image(
                    command,
                    staging.buffer,
                    image.image,
                    L::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
            image_barrier(
                device,
                command,
                image.image,
                image.aspect,
                L::TRANSFER_DST_OPTIMAL,
                layout,
            );
        })
        .unwrap();
    context.destroy_buffer(&staging);
}

/// Reads `aspect` of `image` (in `layout`, left in it), `texel` bytes a pixel
fn download(
    context: &Context,
    image: &Image,
    aspect: vk::ImageAspectFlags,
    layout: vk::ImageLayout,
    texel: u64,
) -> Vec<u8> {
    let size = image.width as u64 * image.height as u64 * texel;
    let staging = context
        .buffer(size, vk::BufferUsageFlags::TRANSFER_DST, true)
        .unwrap();
    context
        .submit_and_wait(|device, command| {
            use vk::ImageLayout as L;
            image_barrier(
                device,
                command,
                image.image,
                image.aspect,
                layout,
                L::TRANSFER_SRC_OPTIMAL,
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(layers(aspect))
                .image_extent(vk::Extent3D {
                    width: image.width,
                    height: image.height,
                    depth: 1,
                });
            // SAFETY: the image is a transfer source, the buffer large enough
            unsafe {
                device.cmd_copy_image_to_buffer(
                    command,
                    image.image,
                    L::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    &[region],
                );
            }
            image_barrier(
                device,
                command,
                image.image,
                image.aspect,
                L::TRANSFER_SRC_OPTIMAL,
                layout,
            );
        })
        .unwrap();
    // SAFETY: the mapping holds `size` bytes the GPU finished writing
    let bytes =
        unsafe { std::slice::from_raw_parts(staging.mapped.unwrap(), size as usize) }.to_vec();
    context.destroy_buffer(&staging);
    bytes
}

fn pool(context: &Context) -> vk::DescriptorPool {
    let sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .descriptor_count(64)];
    // SAFETY: a pool of the test's, destroyed by it
    unsafe {
        context
            .vk()
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(32)
                    .pool_sizes(&sizes),
                None,
            )
            .unwrap()
    }
}

fn whole(image: &Image) -> [vk::Rect2D; 1] {
    [vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: image.width,
            height: image.height,
        },
    }]
}

/// A word of test data for sample `index`: every byte varies, the stencil byte too
fn test_word(index: u32) -> u32 {
    index.wrapping_mul(0x9E37_79B9) ^ 0x5A5A_A5A5
}

/// The EDRAM word `word` of a source surface whose sample `n` (row by row over the image)
/// holds `words(n)`
fn source_word(from: &Surface, width: u32, words: &dyn Fn(u32) -> [u32; 2], word: u32) -> u32 {
    let (x, y, _, part) = from.pixel_of(word);
    words(y * width + x)[part as usize]
}

struct Fixture {
    context: Context,
    transfer: EdramTransfer,
    pool: vk::DescriptorPool,
}

impl Fixture {
    fn new(stencil_export: bool) -> Self {
        let context = Context::new().expect("headless Vulkan required");
        let export = stencil_export && context.device.stencil_export;
        let transfer = EdramTransfer::new(context.vk(), DEPTH_FORMAT, export).unwrap();
        let pool = pool(&context);
        Fixture {
            context,
            transfer,
            pool,
        }
    }

    fn colour_image(&self, width: u32, format: vk::Format) -> Image {
        let image = self
            .context
            .image(
                width,
                ROWS,
                format,
                colour_usage(),
                vk::ImageAspectFlags::COLOR,
            )
            .unwrap();
        self.context
            .submit_and_wait(|device, command| {
                image_barrier(
                    device,
                    command,
                    image.image,
                    image.aspect,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            })
            .unwrap();
        image
    }

    fn depth_image(&self, width: u32) -> Image {
        let image = self
            .context
            .image(width, ROWS, DEPTH_FORMAT, depth_usage(), DEPTH_STENCIL)
            .unwrap();
        self.context
            .submit_and_wait(|device, command| {
                image_barrier(
                    device,
                    command,
                    image.image,
                    image.aspect,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                );
            })
            .unwrap();
        image
    }

    /// A depth image of `width` whose sample `n` holds the depth and stencil of `words(n)`
    /// as `format`, with a set to load from it
    fn depth_source(
        &self,
        width: u32,
        format: DepthFormat,
        words: &dyn Fn(u32) -> u32,
    ) -> (Image, [vk::ImageView; 2], vk::DescriptorSet) {
        let image = self.depth_image(width);
        let count = width * ROWS;
        let depths: Vec<u8> = (0..count)
            .flat_map(|n| {
                crate::depth_color::attachment_depth(words(n), format == DepthFormat::Float24)
                    .to_le_bytes()
            })
            .collect();
        let stencils: Vec<u8> = (0..count).map(|n| words(n) as u8).collect();
        let layout = vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        upload(&self.context, &image, DEPTH, layout, &depths);
        upload(&self.context, &image, STENCIL, layout, &stencils);
        let views = [
            aspect_view(&self.context, &image, DEPTH),
            aspect_view(&self.context, &image, STENCIL),
        ];
        let set = self
            .transfer
            .depth_set(self.context.vk(), self.pool, views[0], views[1])
            .unwrap();
        (image, views, set)
    }

    /// An 8:8:8:8 image of `width` whose sample `n` holds `words(n)`, with a set to load from
    fn colour8_source(&self, width: u32, words: &dyn Fn(u32) -> u32) -> (Image, vk::DescriptorSet) {
        let image = self.colour_image(width, vk::Format::R8G8B8A8_UNORM);
        // Red in the low byte of the word, as the image's bytes are in memory
        let bytes: Vec<u8> = (0..width * ROWS)
            .flat_map(|n| words(n).to_le_bytes())
            .collect();
        upload(
            &self.context,
            &image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            &bytes,
        );
        let set = self
            .transfer
            .colour_set(self.context.vk(), self.pool, image.view)
            .unwrap();
        (image, set)
    }

    /// Loads all of colour image `target` as `to` from `source` and reads it back
    fn load_colour(&self, target: &Image, to: &Reading, source: &Source, texel: u64) -> Vec<u8> {
        self.context
            .submit_and_wait(|device, command| {
                use vk::ImageLayout as L;
                image_barrier(
                    device,
                    command,
                    target.image,
                    target.aspect,
                    L::SHADER_READ_ONLY_OPTIMAL,
                    L::COLOR_ATTACHMENT_OPTIMAL,
                );
                self.transfer
                    .load_colour(
                        device,
                        command,
                        target.view,
                        target.format,
                        to,
                        source,
                        &whole(target),
                    )
                    .unwrap();
            })
            .unwrap();
        download(
            &self.context,
            target,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            texel,
        )
    }

    fn destroy(self, images: &[&Image], views: &[vk::ImageView]) {
        let device = self.context.vk();
        // SAFETY: every submission has completed
        unsafe {
            for &view in views {
                device.destroy_image_view(view, None);
            }
            device.destroy_descriptor_pool(self.pool, None);
        }
        self.transfer.destroy(device);
        for image in images {
            self.context.destroy_image(image);
        }
    }
}

fn colour_reading(base: u32, pitch: u32, format: u32) -> Reading {
    let size = ColorFormat::from_field(format).unwrap().sample_size();
    Reading {
        surface: surface(base, pitch, size, false),
        format,
    }
}

fn depth_reading(base: u32, pitch: u32, floating: bool) -> Reading {
    Reading {
        surface: surface(base, pitch, SampleSize::Bits32, true),
        format: floating as u32,
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn colour_read_at_another_pitch_takes_the_same_edram_words() {
    let fixture = Fixture::new(true);
    // Two tiles a row of tiles, two rows; read as one tile across, four rows of tiles
    let from = colour_reading(5, 160, 0);
    let (source, set) = fixture.colour8_source(160, &test_word);
    let to = colour_reading(5, 80, 0);
    let target = fixture
        .context
        .image(
            80,
            2 * ROWS,
            vk::Format::R8G8B8A8_UNORM,
            colour_usage(),
            vk::ImageAspectFlags::COLOR,
        )
        .unwrap();
    fixture
        .context
        .submit_and_wait(|device, command| {
            image_barrier(
                device,
                command,
                target.image,
                target.aspect,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        })
        .unwrap();
    let load = Source {
        reading: from,
        set,
        image_planes: Planes::WORD,
        fill: 0,
    };
    let pixels = fixture.load_colour(&target, &to, &load, 4);
    for y in 0..2 * ROWS {
        for x in 0..80 {
            let word = to.surface.word(x, y, 0);
            let expected = source_word(&from.surface, 160, &|n| [test_word(n), 0], word);
            let at = (4 * (y * 80 + x)) as usize;
            let got = u32::from_le_bytes(pixels[at..at + 4].try_into().unwrap());
            assert_eq!(got, expected, "pixel ({x}, {y})");
        }
    }
    fixture.destroy(&[&source, &target], &[]);
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn depth_and_stencil_read_as_colour_are_their_edram_words() {
    for (floating, image_planes, fill) in [
        (false, Planes::WORD, 0),
        (true, Planes::WORD, 0),
        // The stencil from a fill, the depth from the image
        (false, Planes::HIGH24, 0x7F),
    ] {
        let fixture = Fixture::new(true);
        let format = DepthFormat::from_field(floating as u32);
        let from = depth_reading(9, 160, floating);
        let (source, views, set) = fixture.depth_source(160, format, &test_word);
        // What the image holds of a word: a float depth above 1 is kept as 1
        let held_word = |n: u32| {
            let (depth, stencil) = format.decode(test_word(n));
            format.encode(depth, stencil)
        };
        let to = colour_reading(9, 160, 0);
        let target = fixture.colour_image(160, vk::Format::R8G8B8A8_UNORM);
        let load = Source {
            reading: from,
            set,
            image_planes,
            fill,
        };
        let pixels = fixture.load_colour(&target, &to, &load, 4);
        for y in 0..ROWS {
            for x in 0..160 {
                let word = to.surface.word(x, y, 0);
                let held = source_word(&from.surface, 160, &|n| [held_word(n), 0], word);
                let expected = held & image_planes.mask() | fill;
                let at = (4 * (y * 160 + x)) as usize;
                let got = u32::from_le_bytes(pixels[at..at + 4].try_into().unwrap());
                assert_eq!(
                    got, expected,
                    "floating {floating} planes {image_planes:?} pixel ({x}, {y})"
                );
            }
        }
        fixture.destroy(&[&source, &target], &views);
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn colour_read_as_depth_and_stencil_is_its_edram_words() {
    for (floating, stencil_export, planes) in [
        (false, true, Planes::WORD),
        (true, true, Planes::WORD),
        (false, false, Planes::WORD),
        (false, true, Planes::HIGH24),
        (false, true, Planes::LOW8),
        (false, false, Planes::LOW8),
    ] {
        let fixture = Fixture::new(stencil_export);
        let from = colour_reading(2046, 160, 0);
        let (source, set) = fixture.colour8_source(160, &test_word);
        let format = DepthFormat::from_field(floating as u32);
        let to = depth_reading(2046, 160, floating);
        let target = fixture.depth_image(160);
        // What the planes not loaded keep
        const KEPT_DEPTH: f32 = 0.25;
        const KEPT_STENCIL: u8 = 0x33;
        let read_only = vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        let count = (160 * ROWS) as usize;
        upload(
            &fixture.context,
            &target,
            DEPTH,
            read_only,
            &KEPT_DEPTH.to_le_bytes().repeat(count),
        );
        upload(
            &fixture.context,
            &target,
            STENCIL,
            read_only,
            &vec![KEPT_STENCIL; count],
        );
        let load = Source {
            reading: from,
            set,
            image_planes: Planes::WORD,
            fill: 0,
        };
        fixture
            .context
            .submit_and_wait(|device, command| {
                image_barrier(
                    device,
                    command,
                    target.image,
                    target.aspect,
                    read_only,
                    DEPTH_LAYOUT,
                );
                fixture.transfer.load_depth(
                    device,
                    command,
                    target.view,
                    DEPTH_LAYOUT,
                    &to,
                    &load,
                    planes,
                    &whole(&target),
                );
            })
            .unwrap();
        let depths = download(&fixture.context, &target, DEPTH, DEPTH_LAYOUT, 4);
        let stencils = download(&fixture.context, &target, STENCIL, DEPTH_LAYOUT, 1);
        for y in 0..ROWS {
            for x in 0..160 {
                let word = to.surface.word(x, y, 0);
                let held = source_word(&from.surface, 160, &|n| [test_word(n), 0], word);
                let (depth, stencil) = format.decode(held);
                let at = (y * 160 + x) as usize;
                let got_depth = f32::from_le_bytes(depths[4 * at..4 * at + 4].try_into().unwrap());
                let case = format!("floating {floating} export {stencil_export} planes {planes:?} pixel ({x}, {y})");
                if planes.contains(Planes::HIGH24) {
                    let stored = crate::depth_color::attachment_depth(held, floating);
                    assert_eq!(got_depth.to_bits(), stored.to_bits(), "depth, {case}");
                    assert_eq!(
                        format.encode(got_depth, stencil),
                        format.encode(depth, stencil),
                        "packed, {case}"
                    );
                } else {
                    assert_eq!(got_depth, KEPT_DEPTH, "kept depth, {case}");
                }
                if planes.contains(Planes::LOW8) {
                    assert_eq!(stencils[at], stencil, "stencil, {case}");
                } else {
                    assert_eq!(stencils[at], KEPT_STENCIL, "kept stencil, {case}");
                }
            }
        }
        fixture.destroy(&[&source, &target], &[]);
    }
}

#[test]
#[ignore = "requires an available headless Vulkan device"]
fn a_64_bit_surface_read_as_32_bits_gives_each_of_its_words() {
    let fixture = Fixture::new(true);
    // 16:16:16:16 float, 40 samples a tile: 80 pixels are two tiles across
    let from = colour_reading(0, 80, 7);
    let halves = |n: u32| -> [u16; 4] {
        // Finite halves whose pairs are finite floats as words too
        [
            0x3C00 + (n % 512) as u16,
            0x3800 + (n % 255) as u16,
            0x4000 + (n % 300) as u16,
            0x3400 + (n % 100) as u16,
        ]
    };
    let words = |n: u32| -> [u32; 2] {
        let [r, g, b, a] = halves(n);
        [
            u32::from(g) << 16 | u32::from(r),
            u32::from(a) << 16 | u32::from(b),
        ]
    };
    let source = fixture.colour_image(80, vk::Format::R16G16B16A16_SFLOAT);
    let bytes: Vec<u8> = (0..80 * ROWS)
        .flat_map(|n| halves(n).into_iter().flat_map(u16::to_le_bytes))
        .collect();
    upload(
        &fixture.context,
        &source,
        vk::ImageAspectFlags::COLOR,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        &bytes,
    );
    let set = fixture
        .transfer
        .colour_set(fixture.context.vk(), fixture.pool, source.view)
        .unwrap();
    // 32 float: its image holds each word's bits as they are
    let to = colour_reading(0, 160, 14);
    let target = fixture.colour_image(160, vk::Format::R32_SFLOAT);
    let load = Source {
        reading: from,
        set,
        image_planes: Planes::WORD,
        fill: 0,
    };
    let pixels = fixture.load_colour(&target, &to, &load, 4);
    for y in 0..ROWS {
        for x in 0..160 {
            let word = to.surface.word(x, y, 0);
            let expected = source_word(&from.surface, 80, &words, word);
            let at = (4 * (y * 160 + x)) as usize;
            let got = u32::from_le_bytes(pixels[at..at + 4].try_into().unwrap());
            assert_eq!(got, expected, "pixel ({x}, {y})");
        }
    }
    fixture.destroy(&[&source, &target], &[]);
}
