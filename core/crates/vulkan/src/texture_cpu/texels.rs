// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Packing endian-corrected Xenos texels into linear rows, faces and slices.
//! Tight 2D rows can be borrowed when their components need no conversion.

use crate::xenos_formats::{FORMAT_24_8_FLOAT, FORMAT_32_32_32_FLOAT, THREE_FLOAT_BYTES};
use frey_gpu::tiling;
use std::borrow::Cow;

/// An R8 upload can use a tightly packed guest view directly. When rows have
/// padding, gather just their visible bytes in one pass through the source.
pub(crate) fn r8_texels<'a>(
    source: &'a [u8],
    width: u32,
    pitch: u32,
    packed: &'a mut Vec<u8>,
) -> &'a [u8] {
    if width == pitch {
        return source;
    }
    let (width, pitch) = (width as usize, pitch as usize);
    packed.clear();
    packed.reserve(source.len().div_ceil(pitch) * width);
    // The slice may start partway into row zero, leaving a short final row.
    for row in source.chunks(pitch) {
        packed.extend_from_slice(&row[..width]);
    }
    packed
}

/// The fetch swizzle (SQ_TEX_3 SWIZ_X..W: 0-3 a component, 4 zero, 5 one) over decoded
/// X, Y, Z, W. Identity leaves the texels unchanged. A selector past one is read as one.
pub(crate) fn swizzle_rgba8(texels: &mut [u8], swizzle: u32) {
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
    (left, top): (u32, u32),
) -> Vec<u8> {
    let texel = THREE_FLOAT_BYTES as usize;
    let mut texels = Vec::with_capacity((width * height * 16) as usize);
    for y in 0..height {
        for x in 0..width {
            let index = if tiled {
                tiling::tiled_offset(x + left, y + top, pitch, THREE_FLOAT_BYTES)
            } else {
                (y + top) * pitch + x + left
            } as usize;
            texels.extend_from_slice(&source[index * texel..(index + 1) * texel]);
            texels.extend_from_slice(&1.0f32.to_le_bytes());
        }
    }
    texels
}

/// A single endian-corrected face, ready for Vulkan. RGB needs a fourth
/// component and D24FS8 needs depth conversion even when the rows are tight.
pub(crate) fn typed_face_texels(
    source: &[u8],
    (width, height, pitch): (u32, u32, u32),
    tiled: bool,
    unit: u32,
    format: u32,
    tail: (u32, u32),
) -> Cow<'_, [u8]> {
    if format == FORMAT_32_32_32_FLOAT {
        return Cow::Owned(three_float_texels(
            source,
            (width, height, pitch),
            tiled,
            tail,
        ));
    }
    if !tiled && width == pitch && tail == (0, 0) && format != FORMAT_24_8_FLOAT {
        let bytes = width as usize * height as usize * unit as usize;
        return Cow::Borrowed(&source[..bytes]);
    }
    let mut texels = vec![0; width as usize * height as usize * unit as usize];
    gather_linear_texels(
        source,
        (width, height, pitch),
        tiled,
        unit,
        tail,
        &mut texels,
    );
    if format == FORMAT_24_8_FLOAT {
        for word in texels.as_chunks_mut::<4>().0 {
            *word = crate::depth_color::clear_depth(u32::from_le_bytes(*word), true).to_le_bytes();
        }
    }
    Cow::Owned(texels)
}

/// The typed cube path currently accepts only 16-bit texels. Write each face
/// directly to its final position. The last source face may lack trailing padding.
pub(crate) fn typed_cube_16(
    source: &[u8],
    size: (u32, u32, u32),
    tiled: bool,
    stride: u32,
    tail: (u32, u32),
) -> Vec<u8> {
    let (width, height, _) = size;
    let faces = source.chunks(stride as usize);
    let face_bytes = width as usize * height as usize * 2;
    let mut packed = vec![0; faces.len() * face_bytes];
    for (face, dst) in faces.zip(packed.chunks_exact_mut(face_bytes)) {
        gather_linear_texels(face, size, tiled, 2, tail, dst);
    }
    packed
}

/// Unpack one face, skipping pitch padding.
fn gather_linear_texels(
    source: &[u8],
    (width, height, pitch): (u32, u32, u32),
    tiled: bool,
    texel_bytes: u32,
    (left, top): (u32, u32),
    texels: &mut [u8],
) {
    let bytes = texel_bytes as usize;
    let row = width as usize * bytes;
    if !tiled && width == pitch && (left, top) == (0, 0) {
        texels.copy_from_slice(&source[..texels.len()]);
    } else if !tiled {
        for (y, dst) in texels.chunks_exact_mut(row).enumerate() {
            let at = ((y + top as usize) * pitch as usize + left as usize) * bytes;
            dst.copy_from_slice(&source[at..at + row]);
        }
    } else if bytes == 4 {
        tiling::unpack_tiled_32_rows(source, texels, width, width, pitch, (left, top), 0..height);
    } else {
        for y in 0..height {
            for x in 0..width {
                let at =
                    tiling::tiled_offset(x + left, y + top, pitch, texel_bytes) as usize * bytes;
                let dst = y as usize * row + x as usize * bytes;
                texels[dst..dst + bytes].copy_from_slice(&source[at..at + bytes]);
            }
        }
    }
}

/// Writes a tiled 32-bit volume as linear texels, x then y then z.
pub(crate) fn untile_volume(
    source: &[u8],
    width: u32,
    height: u32,
    depth: u32,
    (left, top): (u32, u32),
    dst: &mut [u8],
) {
    let mut out = 0;
    for z in 0..depth {
        for y in 0..height {
            for x in 0..width {
                let at =
                    frey_gpu::tiling::tiled_volume_offset_32(x + left, y + top, z) as usize * 4;
                dst[out..out + 4].copy_from_slice(&source[at..at + 4]);
                out += 4;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xenos_formats::{FORMAT_32_32_32_32_FLOAT, FORMAT_32_FLOAT};

    #[test]
    fn linear_r8_can_borrow_tight_rows_and_discards_padding() {
        let mut scratch = vec![255; 32];
        let source = [1, 2, 3, 99, 4, 5, 6, 98];
        let tight = r8_texels(&source, 4, 4, &mut scratch);
        assert_eq!(tight.as_ptr(), source.as_ptr());
        assert_eq!(tight, &source);
        assert_eq!(r8_texels(&source, 3, 4, &mut scratch), &[1, 2, 3, 4, 5, 6]);
        // A left offset shortens the last row without losing a texel.
        assert_eq!(r8_texels(&source[1..], 2, 4, &mut scratch), &[2, 3, 5, 6]);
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
        let texels = typed_face_texels(
            &source,
            (2, 2, 2),
            false,
            16,
            FORMAT_32_32_32_32_FLOAT,
            (0, 0),
        );
        assert_eq!(texels.as_ptr(), source.as_ptr());
        assert_eq!(&*texels, &source[..64]);
    }

    #[test]
    fn tight_rgb_rows_still_need_a_fourth_component() {
        let rgb = typed_face_texels(
            &[0; 12],
            (1, 1, 1),
            false,
            12,
            FORMAT_32_32_32_FLOAT,
            (0, 0),
        );
        assert_eq!(&rgb[12..], &1.0f32.to_le_bytes());
    }

    #[test]
    fn a_24_8_float_texture_is_sampled_as_its_float_depth() {
        // E4M20 0.5 with stencil A5, then 0.25 with stencil 5A and optional padding.
        let words = [0xE000_00A5u32, 0xD000_005A, 0xFFFF_FFFF];
        let source: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        for pitch in [2, 3] {
            let face = |format| typed_face_texels(&source, (2, 1, pitch), false, 4, format, (0, 0));
            let texels = face(FORMAT_24_8_FLOAT);
            let depths: Vec<f32> = texels
                .chunks_exact(4)
                .map(|t| f32::from_le_bytes(t.try_into().unwrap()))
                .collect();
            assert_eq!(depths, [0.5, 0.25]);
            assert_eq!(&*face(FORMAT_32_FLOAT), &source[..8]);
        }
    }

    #[test]
    fn linear_texels_skip_the_pitch_padding() {
        // Pitch of 4 texels, width 2, two bytes each. The row's last two texels are padding.
        let source = [1, 2, 3, 4, 9, 9, 9, 9, 5, 6, 7, 8, 9, 9, 9, 9];
        let mut texels = [0; 8];
        gather_linear_texels(&source, (2, 2, 4), false, 2, (0, 0), &mut texels);
        assert_eq!(texels, [1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn cube_faces_skip_row_and_face_padding() {
        let stride = 4096;
        for (pitch, tiled) in [(5, false), (32, false), (32, true)] {
            let size = (5, 5, pitch);
            let source: Vec<u8> = (0..5 * stride + 2048).map(|i| (i % 251) as u8).collect();
            let mut expected = Vec::new();
            for face in source.chunks(stride) {
                expected.extend_from_slice(&typed_face_texels(
                    face,
                    size,
                    tiled,
                    2,
                    crate::xenos_formats::FORMAT_16,
                    (0, 0),
                ));
            }
            assert_eq!(expected.len(), 6 * 5 * 5 * 2);
            assert_eq!(
                typed_cube_16(&source, size, tiled, stride as u32, (0, 0)),
                expected
            );
        }
    }

    #[test]
    fn each_typed_cube_face_has_its_own_packed_corner() {
        const STRIDE: usize = 4096;
        let mut source = vec![0; 5 * STRIDE + 8 * 32 * 2];
        for (i, face) in source.chunks_mut(STRIDE).enumerate() {
            for row in face.chunks_exact_mut(32 * 2).take(8) {
                row[16 * 2..24 * 2].fill(i as u8 + 1);
            }
        }
        let texels = typed_cube_16(&source, (8, 8, 32), false, STRIDE as u32, (16, 0));
        assert_eq!(texels.len(), 6 * 8 * 8 * 2);
        for (i, face) in texels.chunks_exact(8 * 8 * 2).enumerate() {
            assert!(face.iter().all(|&v| v == i as u8 + 1));
        }
    }

    #[test]
    fn a_tiled_volume_comes_out_x_then_y_then_z() {
        let (width, height, depth) = (2, 2, 2);
        let mut source = vec![0u8; 1024 * 4];
        for i in 0..1024 {
            source[i * 4..i * 4 + 4].copy_from_slice(&(i as u32).to_le_bytes());
        }
        let mut dst = vec![0u8; 8 * 4];
        untile_volume(&source, width, height, depth, (0, 0), &mut dst);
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
}
