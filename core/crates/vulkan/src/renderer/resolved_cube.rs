// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Cube textures assembled from six consecutive resolve outputs. A cached cube is valid
//! only for the same face size and all six source versions. Replaced views retire with
//! their submission so recorded commands can still use them.

use super::{Context, DrawnCopy, Image, PassEnd, SampledView, VulkanRenderer, CUBE_FACE_ALIGNMENT};
use crate::context::CUBE_FACES;
use ash::vk;
use frey_gpu::tiling;

/// A cube image whose faces are copied from resolve outputs (`resolved_cube`)
pub(super) struct ResolvedCube {
    pub(super) image: Image,
    /// One 2D view per face: the faces are drawn into (`copy`)
    pub(super) faces: [vk::ImageView; CUBE_FACES as usize],
    /// The faces' versions (`Resolved::version`) when they were last copied in
    copied: Option<[u64; CUBE_FACES as usize]>,
}

impl ResolvedCube {
    fn new(context: &Context, size: u32, format: vk::Format) -> Result<ResolvedCube, String> {
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        let image = context
            .image_cube(size, format, usage)
            .map_err(|error| error.to_string())?;
        let mut cube = ResolvedCube {
            image,
            faces: [vk::ImageView::null(); CUBE_FACES as usize],
            copied: None,
        };
        for layer in 0..CUBE_FACES {
            // SAFETY: an attachment view of one layer of the live cube image.
            let face = unsafe {
                context.vk().create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(cube.image.image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .level_count(1)
                                .base_array_layer(layer)
                                .layer_count(1),
                        ),
                    None,
                )
            };
            match face {
                Ok(face) => cube.faces[layer as usize] = face,
                Err(error) => {
                    cube.destroy(context);
                    return Err(error.to_string());
                }
            }
        }
        Ok(cube)
    }

    /// The cube was never recorded, or all queue work that used it has ended.
    pub(super) fn destroy(self, context: &Context) {
        for face in self.faces {
            // SAFETY: the face is unused or null. Destroy it before the image.
            unsafe { context.vk().destroy_image_view(face, None) };
        }
        context.destroy_image(&self.image);
    }
}

impl VulkanRenderer {
    /// Each face starts on a 4 KiB boundary, as in uploaded cube maps. Missing or
    /// mismatched sources leave the cached cube untouched and fall back to memory.
    pub(super) fn resolved_cube(
        &mut self,
        address: u32,
        size: u32,
    ) -> Result<Option<SampledView>, String> {
        let Some(first) = self.resolved.get(&address) else {
            return Ok(None);
        };
        let (format, bytes) = if first.image.format == vk::Format::R16_UNORM {
            (vk::Format::R16_UNORM, 2)
        } else {
            (vk::Format::R8G8B8A8_UNORM, 4)
        };
        let stride = tiling::tiled_extent(size, size, bytes).next_multiple_of(CUBE_FACE_ALIGNMENT);
        let faces: [u32; CUBE_FACES as usize] =
            std::array::from_fn(|face| address + face as u32 * stride);
        // Validate dimensions and collect the exact version in one lookup per face.
        let mut versions = [0; CUBE_FACES as usize];
        for (version, face) in versions.iter_mut().zip(faces) {
            let Some(source) = self.resolved.get(&face) else {
                return Ok(None);
            };
            if source.image.width != size
                || source.image.height != size
                || (source.image.format == vk::Format::R16_UNORM)
                    != (format == vk::Format::R16_UNORM)
            {
                return Ok(None);
            }
            *version = source.version;
        }
        let cached = self
            .resolved_cubes
            .get(&address)
            .filter(|cube| cube.image.width == size && cube.image.format == format);
        if let Some(cube) = cached.filter(|cube| cube.copied == Some(versions)) {
            return Ok(Some(SampledView::of(&cube.image)));
        }
        let replacement = match cached {
            Some(_) => None,
            None => Some(ResolvedCube::new(&self.context, size, format)?),
        };
        let cube = cached.or(replacement.as_ref()).expect("cached or created");
        let (image, aspect) = (cube.image.image, cube.image.aspect);
        // Each view addresses a single layer. A new cube or a failed copy has no
        // trustworthy layers, so the next successful copy fills all six.
        let previous = cube.copied;
        let changed = faces
            .into_iter()
            .zip(cube.faces)
            .enumerate()
            .filter_map(|(i, pair)| {
                previous
                    .is_none_or(|old| old[i] != versions[i])
                    .then_some(pair)
            });
        let old_layout = if replacement.is_some() {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        // Draws and barriers: outside any pass
        self.end_pass(PassEnd::ResolvedCube);
        self.rec.barrier(
            image,
            aspect,
            old_layout,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        );
        let copy = self.copy_resolved_cube_faces(address, size, format, changed);
        self.rec.barrier(
            image,
            aspect,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        if let Err(error) = copy {
            if let Some(cube) = replacement {
                self.discard_resolved_cube(cube);
            } else {
                self.resolved_cubes
                    .get_mut(&address)
                    .expect("cached")
                    .copied = None;
            }
            return Err(error);
        }
        if let Some(cube) = replacement {
            if let Some(old) = self.resolved_cubes.insert(address, cube) {
                self.discard_resolved_cube(old);
            }
        }
        let cube = self.resolved_cubes.get_mut(&address).expect("made");
        cube.copied = Some(versions);
        Ok(Some(SampledView::of(&cube.image)))
    }
    fn discard_resolved_cube(&mut self, cube: ResolvedCube) {
        self.garbage.attachment_views.extend(
            cube.faces
                .into_iter()
                .filter(|&face| face != vk::ImageView::null()),
        );
        self.discard_image(cube.image);
    }
    fn copy_resolved_cube_faces(
        &mut self,
        address: u32,
        size: u32,
        format: vk::Format,
        changed: impl Iterator<Item = (u32, vk::ImageView)>,
    ) -> Result<(), String> {
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: size,
                height: size,
            },
        };
        for (face, target) in changed {
            let resolved = self.resolved.get_mut(&face).expect("checked");
            if resolved.layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                self.rec.barrier(
                    resolved.image.image,
                    resolved.image.aspect,
                    resolved.layout,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
                resolved.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            }
            let source = resolved.image.view;
            self.copy_by_drawing(DrawnCopy {
                source,
                address,
                layer: Some((target, format)),
                area,
                delta: [0, 0],
                scale: 1.0,
                gather: crate::copy::Gather::Texel,
                clamp: crate::copy::Clamp::None,
            })?;
        }
        Ok(())
    }
}
