// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Index buffer decoding, primitive restart expansion, quad/rectangle list expansion,
//! and quad-patch tessellation grid generation for Xenos draw calls.
//!
//! Sources: the renderer's existing primitive conventions and R6xx tessellation register
//! descriptions (see `patch_cells`). Invariant: guest tessellation levels always produce
//! 1..=MAX_PATCH_SEGMENTS segments, including non-finite IEEE-754 values.

use ash::vk;
use frey_gpu::bus::GpuBus;
use frey_gpu::renderer::Draw;

use crate::geometry_state::{
    primitive, reg, MAX_PATCH_SEGMENTS, MULTI_PRIM_IB_ENABLE, QUAD_PATCH_EDGES, SOURCE_AUTO,
    SOURCE_DMA, SOURCE_IMMEDIATE, TESS_MODE_ADAPTIVE, TESS_MODE_MASK, VGT_HOS_CNTL,
    VGT_HOS_MAX_TESS_LEVEL, VGT_HOS_MIN_TESS_LEVEL, VGT_MULTI_PRIM_IB_RESET_INDEX,
};
use crate::guest_data::{float_to_half, half_to_f32, read_swapped_words_into};
use crate::shader;

/// Debug flags read during index/patch expansion.
pub(crate) struct IndexDebug<'a> {
    pub log_draw_state: bool,
    pub log_patches: Option<&'a str>,
    pub patch: Option<u32>,
    pub log_unknown_primitives: bool,
}

/// Segments a side of a quad patch tessellated at `level`: the level + 1 (Fable II's
/// terrain: level 15.0, and its per-layer vertex masks have 33 texels a grid cell of two
/// patches, 16 segments each, plus the edge). Approximation: a fractional level (adaptive
/// mode) rounds up, and a patch takes one count for all four edges.
pub(crate) fn patch_segments(level: f32) -> u32 {
    // Clamp before integer conversion: a positive infinity or a large finite level
    // saturates an f32-to-u32 cast, and adding one would overflow before the clamp.
    // `max` keeps the existing NaN policy (the minimum level, zero).
    let level = level.max(0.0).ceil().min((MAX_PATCH_SEGMENTS - 1) as f32);
    level as u32 + 1
}

/// Writes the final index list into `source` (reusing `words` as scratch) and returns its
/// Vulkan topology and largest emitted index. Restart expansion tracks the maximum before
/// duplicate triangle corners are emitted.
pub(crate) fn indices(
    bus: &mut dyn GpuBus,
    draw: &Draw,
    words: &mut Vec<u32>,
    source: &mut Vec<u32>,
    dbg: IndexDebug<'_>,
) -> Result<(vk::PrimitiveTopology, Option<u32>), String> {
    let count = draw.count();
    read_indices(bus, draw, words, source)?;
    indices_from_source(bus, draw, words, source, dbg, count)
}

/// The draw's raw indices into `source` (`words`: scratch): 0..count, the packet's or the
/// guest buffer's with its endian swap
pub(crate) fn read_indices(
    bus: &mut dyn GpuBus,
    draw: &Draw,
    words: &mut Vec<u32>,
    source: &mut Vec<u32>,
) -> Result<(), String> {
    let count = draw.count();
    match draw.source_select() {
        SOURCE_AUTO => {
            source.clear();
            source.extend(0..count);
        }
        SOURCE_IMMEDIATE => {
            source.clear();
            if draw.index_32() {
                source.extend(draw.payload.iter().take(count as usize).copied())
            } else {
                // Two 16-bit indices per word, the first in the low half
                source.extend(
                    draw.payload
                        .iter()
                        .flat_map(|&word| [word & 0xFFFF, word >> 16])
                        .take(count as usize),
                )
            }
        }
        SOURCE_DMA => {
            // A byte address: 16-bit index buffers may start at a 2-byte boundary (NFS MW's
            // car parts), so only the bits below the index size are dropped
            let size = if draw.index_32() { 4 } else { 2 };
            let base = draw.payload.first().copied().unwrap_or(0) & !(size - 1);
            let swap = draw.payload.get(1).copied().unwrap_or(0) >> 30;
            // Whole words read from the word boundary, the endian swap applied to each as
            // for vertex buffers (a byte address XOR, R600 ISA "ENDIAN_SWAP"), then the
            // indices from `base`, little-endian: 8-in-32 on 16-bit indices also exchanges
            // the two indices of a word
            let skip = (base & 3) as usize;
            let length = (count * size) as usize;
            if size == 4 {
                read_swapped_words_into(bus, base, count as usize, swap, source);
            } else {
                read_swapped_words_into(bus, base & !3, (skip + length).div_ceil(4), swap, words);
                // Two indices per word, the lower address in the low half: on the
                // little-endian host the words are the indices as u16 in order
                // SAFETY: u32 words viewed as twice as many u16 (no padding, aligned)
                let halves = unsafe {
                    std::slice::from_raw_parts(words.as_ptr().cast::<u16>(), words.len() * 2)
                };
                let first = skip / 2;
                source.clear();
                source.extend(
                    halves[first..first + count as usize]
                        .iter()
                        .map(|&index| index as u32),
                );
            }
        }
        other => return Err(format!("index source {other}")),
    }
    Ok(())
}

/// `indices` past reading: the list for Vulkan made from the raw indices in `source`
fn indices_from_source(
    bus: &mut dyn GpuBus,
    draw: &Draw,
    words: &mut Vec<u32>,
    source: &mut Vec<u32>,
    dbg: IndexDebug<'_>,
    count: u32,
) -> Result<(vk::PrimitiveTopology, Option<u32>), String> {
    if dbg.log_draw_state {
        let r = bus.registers();
        eprintln!(
            "draw prim {} count {} ffff {} max {} mode {:08X} reset {:08X} offset {}",
            draw.primitive(),
            count,
            source
                .iter()
                .filter(|&&i| i == 0xFFFF || i == 0xFFFF_FFFF)
                .count(),
            source
                .iter()
                .filter(|&&i| i != 0xFFFF && i != 0xFFFF_FFFF)
                .max()
                .unwrap_or(&0),
            r.get(reg::PA_SU_SC_MODE_CNTL),
            r.get(0x2103),
            r.get(reg::VGT_INDX_OFFSET)
        );
    }
    use primitive::*;
    // Primitive restart (PA_SU_SC_MODE_CNTL MULTI_PRIM_IB_ENA, reset index
    // VGT_MULTI_PRIM_IB_RESET_INDX): strips and fans broken at the reset index become lists.
    // Kept as indices, the reset vertex stretched Fable II's buildings across its screen
    let restart = bus.registers().get(reg::PA_SU_SC_MODE_CNTL) & MULTI_PRIM_IB_ENABLE != 0;
    let reset = bus.registers().get(VGT_MULTI_PRIM_IB_RESET_INDEX);
    let restarted = restart
        && matches!(draw.primitive(), TRIANGLE_STRIP | TRIANGLE_FAN | LINE_STRIP)
        && source.contains(&reset);
    let offset = bus.registers().get(reg::VGT_INDX_OFFSET);
    if restarted {
        words.clear();
        let mut maximum = None;
        for run in source.split(|&index| index == reset) {
            // Only vertices that reach an emitted primitive contribute to the maximum.
            // Offset after splitting: a wrapped index may equal the raw reset value.
            let minimum = if draw.primitive() == LINE_STRIP { 2 } else { 3 };
            if run.len() < minimum {
                continue;
            }
            let (mut a, mut b) = (run[0].wrapping_add(offset), run[1].wrapping_add(offset));
            let mut run_maximum = a.max(b);
            match draw.primitive() {
                TRIANGLE_STRIP => {
                    for (i, &index) in run[2..].iter().enumerate() {
                        let c = index.wrapping_add(offset);
                        run_maximum = run_maximum.max(c);
                        // Every other triangle swaps two corners to keep the winding
                        if i % 2 == 0 {
                            words.extend([a, b, c]);
                        } else {
                            words.extend([b, a, c]);
                        }
                        (a, b) = (b, c);
                    }
                }
                TRIANGLE_FAN => {
                    for &index in &run[2..] {
                        let c = index.wrapping_add(offset);
                        run_maximum = run_maximum.max(c);
                        words.extend([a, b, c]);
                        b = c;
                    }
                }
                _ => {
                    words.extend([a, b]);
                    for &index in &run[2..] {
                        let c = index.wrapping_add(offset);
                        run_maximum = run_maximum.max(c);
                        words.extend([b, c]);
                        b = c;
                    }
                }
            }
            maximum = Some(maximum.unwrap_or(0).max(run_maximum));
        }
        std::mem::swap(words, source);
        let topology = if draw.primitive() == LINE_STRIP {
            vk::PrimitiveTopology::LINE_LIST
        } else {
            vk::PrimitiveTopology::TRIANGLE_LIST
        };
        return Ok((topology, maximum));
    }
    let adaptive_quad_patch = draw.primitive() == QUAD_PATCH
        && bus.registers().get(VGT_HOS_CNTL) & TESS_MODE_MASK == TESS_MODE_ADAPTIVE;
    // Adaptive QUAD_PATCH buffers hold IEEE-754 f32 edge tessellation factors, not vertex
    // indices — adding VGT_INDX_OFFSET would corrupt their float bits.
    if offset != 0 && !adaptive_quad_patch {
        for index in source.iter_mut() {
            *index = index.wrapping_add(offset);
        }
    }
    let topology = match draw.primitive() {
        POINT_LIST => vk::PrimitiveTopology::POINT_LIST,
        LINE_LIST => vk::PrimitiveTopology::LINE_LIST,
        LINE_STRIP => vk::PrimitiveTopology::LINE_STRIP,
        TRIANGLE_LIST => vk::PrimitiveTopology::TRIANGLE_LIST,
        TRIANGLE_STRIP => vk::PrimitiveTopology::TRIANGLE_STRIP,
        TRIANGLE_FAN => vk::PrimitiveTopology::TRIANGLE_FAN,
        QUAD_LIST => {
            words.clear();
            words.extend(
                source
                    .chunks_exact(4)
                    .flat_map(|q| [q[0], q[1], q[2], q[0], q[2], q[3]]),
            );
            std::mem::swap(words, source);
            vk::PrimitiveTopology::TRIANGLE_LIST
        }
        // Expanded to quads with the vertex data (`expand_rectangles`)
        RECTANGLE_LIST => vk::PrimitiveTopology::PATCH_LIST,
        // Quad patches tessellated into grids (`shader::quad_patch_vertex`; the vertex
        // shader makes each vertex's (u, v), `shader::ControlConstants::patch`)
        QUAD_PATCH => {
            // Debugging (env FREY_LOG_PATCHES): each patch draw's factors (distinct values)
            if let Some(mode) = dbg.log_patches {
                let mut factors: Vec<u32> = source.clone();
                factors.sort_unstable();
                factors.dedup();
                let shown: Vec<f32> = factors.iter().take(8).map(|&f| f32::from_bits(f)).collect();
                if mode == "all" {
                    let all: Vec<f32> = source.iter().map(|&f| f32::from_bits(f)).collect();
                    eprintln!(
                        "patch factors ib {:08X}: {all:?}",
                        draw.payload.first().copied().unwrap_or(0)
                    );
                }
                eprintln!(
                    "patch draw: {} values, mode {:08X}, factors {:?} vs {:016x} ps {:016x}",
                    source.len(),
                    bus.registers().get(VGT_HOS_CNTL),
                    shown,
                    draw.vertex_hash,
                    draw.pixel_hash
                );
            }
            let patches = patch_cells(bus, source);
            let quad = dbg.patch.unwrap_or(shader::PATCH_QUAD) & shader::PATCH_QUAD != 0;
            patch_grid(&patches, quad, source);
            vk::PrimitiveTopology::TRIANGLE_LIST
        }
        other => {
            // Log a few unknown draws by default, or all of them when explicitly tracing.
            static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if dbg.log_unknown_primitives
                || SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8
            {
                let r = bus.registers();
                eprintln!(
                    "primitive {other}: vs {:016x} count {count} indices {:?} mode {:08X} vgt {:08X?}",
                    {
                        use std::hash::{Hash, Hasher};
                        let mut hasher = std::collections::hash_map::DefaultHasher::new();
                        draw.vertex_shader.to_vec().hash(&mut hasher);
                        hasher.finish()
                    },
                    &source[..source.len().min(6)],
                    r.get(reg::PA_SU_SC_MODE_CNTL),
                    (0x2100..0x2108).map(|i| r.get(i)).collect::<Vec<_>>()
                );
                for constant in [8u32, 11, 46, 47, 72, 113, 114, 115, 254, 255] {
                    let base = reg::FLOAT_CONSTANTS + 4 * constant;
                    let value: Vec<f32> = (0..4).map(|i| f32::from_bits(r.get(base + i))).collect();
                    eprintln!("  C{constant} = {value:?}");
                }
            }
            return Err(format!("primitive type {other}"));
        }
    };
    Ok((topology, source.iter().copied().max()))
}

/// Rectangle lists: three corners per rectangle, the hardware completes the fourth. The
/// corner with the right angle is found from decoded positions. The position attribute
/// is completed per component in its own format: treating packed 16-bit positions as
/// float words can duplicate a corner and discard one fullscreen triangle. Other words
/// retain the existing float interpolation (identical packed attributes are copied).
pub(crate) fn expand_rectangles(
    indices: &[u32],
    data: &mut [Vec<u32>],
    strides: &[u32],
    position: Option<(usize, u32)>,
    position_format: u32,
    position_signed: bool,
) -> Result<Vec<u32>, String> {
    let (position_slot, position_offset) = position.ok_or("rectangle list without positions")?;
    if position_slot >= data.len() || position_slot >= strides.len() {
        return Err("rectangle position slot outside its vertex buffers".into());
    }
    let packed = shader::packed_layout(position_format);
    let integer = |raw: u32, bits: u32| -> i64 {
        if position_signed {
            ((raw << (32 - bits)) as i32 >> (32 - bits)) as i64
        } else {
            raw as i64
        }
    };
    let mut expanded: Vec<Vec<u32>> = vec![Vec::new(); data.len()];
    let mut out = Vec::with_capacity(indices.len() * 2);
    for (rectangle, corners) in indices.chunks_exact(3).enumerate() {
        let stride = strides[position_slot] as usize;
        let point = |v: u32| -> Result<(f32, f32), String> {
            let at = v as usize * stride + position_offset as usize;
            let word = |i: usize| {
                data[position_slot]
                    .get(i)
                    .copied()
                    .ok_or_else(|| "rectangle position outside its vertex buffer".to_string())
            };
            let component = |axis: usize| -> Result<f32, String> {
                if let Some((fields, half)) = &packed {
                    let &(index, shift, bits) = fields
                        .get(axis)
                        .ok_or("rectangle position needs two components")?;
                    let mask = u32::MAX >> (32 - bits);
                    let raw = (word(at + index as usize)? >> shift) & mask;
                    Ok(if *half {
                        half_to_f32(raw as u16)
                    } else {
                        integer(raw, bits) as f32
                    })
                } else {
                    Ok(f32::from_bits(word(at + axis)?))
                }
            };
            let p = (component(0)?, component(1)?);
            if !p.0.is_finite() || !p.1.is_finite() {
                return Err("rectangle position is not finite".into());
            }
            Ok(p)
        };
        let p: Vec<(f32, f32)> = corners
            .iter()
            .map(|&v| point(v))
            .collect::<Result<_, _>>()?;
        // The corner whose two edges are most nearly perpendicular
        let right = (0..3)
            .min_by(|&a, &b| {
                let cosine = |k: usize| {
                    let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                    let (u, w) = (
                        (p[i].0 - p[k].0, p[i].1 - p[k].1),
                        (p[j].0 - p[k].0, p[j].1 - p[k].1),
                    );
                    (u.0 * w.0 + u.1 * w.1).abs() / ((u.0.hypot(u.1) * w.0.hypot(w.1)).max(1e-9))
                };
                cosine(a).total_cmp(&cosine(b))
            })
            .expect("three corners");
        let (k, i, j) = (
            corners[right],
            corners[(right + 1) % 3],
            corners[(right + 2) % 3],
        );
        for (slot, slot_data) in data.iter().enumerate() {
            let stride = strides[slot] as usize;
            let vertex = |v: u32| -> Vec<u32> {
                (0..stride)
                    .map(|w| slot_data.get(v as usize * stride + w).copied().unwrap_or(0))
                    .collect()
            };
            let (vk_, vi, vj) = (vertex(k), vertex(i), vertex(j));
            let mut fourth: Vec<u32> = (0..stride)
                .map(|w| {
                    if vk_[w] == vi[w] && vi[w] == vj[w] {
                        vk_[w]
                    } else {
                        let value =
                            f32::from_bits(vi[w]) + f32::from_bits(vj[w]) - f32::from_bits(vk_[w]);
                        value.to_bits()
                    }
                })
                .collect();
            if slot == position_slot {
                if let Some((fields, half)) = &packed {
                    for &(word, shift, bits) in fields {
                        let at = position_offset as usize + word as usize;
                        if at >= stride {
                            return Err("rectangle position attribute outside its stride".into());
                        }
                        let mask = u32::MAX >> (32 - bits);
                        let field = |v: &[u32]| (v[at] >> shift) & mask;
                        let raw = if *half {
                            let value = half_to_f32(field(&vi) as u16)
                                + half_to_f32(field(&vj) as u16)
                                - half_to_f32(field(&vk_) as u16);
                            float_to_half(value.to_bits()) as u32
                        } else {
                            let value = integer(field(&vi), bits) + integer(field(&vj), bits)
                                - integer(field(&vk_), bits);
                            let (low, high) = if position_signed {
                                (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
                            } else {
                                (0, mask as i64)
                            };
                            value.clamp(low, high) as u32 & mask
                        };
                        fourth[at] = (fourth[at] & !(mask << shift)) | ((raw & mask) << shift);
                    }
                }
            }
            for words in [vk_, vi, vj, fourth] {
                expanded[slot].extend(words);
            }
        }
        let base = 4 * rectangle as u32;
        out.extend([base + 1, base, base + 2, base + 1, base + 2, base + 3]);
    }
    for (slot, words) in expanded.into_iter().enumerate() {
        data[slot] = words;
    }
    Ok(out)
}

/// Each quad patch of a draw as (its number, segments a side), from the raw indices (with
/// VGT_INDX_OFFSET added, except adaptive draws': their values are edge factors).
/// Adaptive mode reads a factor per edge: the largest of a patch's edges, clamped to
/// VGT_HOS_MIN/MAX_TESS_LEVEL, sets its segments (R6xx reference; one level a patch, the
/// edges are not cut apart); the other modes take the level from VGT_HOS_MAX_TESS_LEVEL.
/// The patch number is the index with VGT_INDX_OFFSET (Xenos' grouper reads it as
/// VGT_GRP_INDEX_32, "with index offset and clamp": Fable II's colour terrain sets
/// VGT_GROUP_VECT_0_FMT_CNTL so, a patch a draw, the offset choosing the quarter of the cell;
/// rebuilt from 0, every draw took the first quarter). Adaptive draws' patches count from 0
pub(crate) fn patch_cells(bus: &mut dyn GpuBus, source: &[u32]) -> Vec<(u32, u32)> {
    let r = bus.registers();
    let adaptive = r.get(VGT_HOS_CNTL) & TESS_MODE_MASK == TESS_MODE_ADAPTIVE;
    let (min_level, max_level) = (
        f32::from_bits(r.get(VGT_HOS_MIN_TESS_LEVEL)),
        f32::from_bits(r.get(VGT_HOS_MAX_TESS_LEVEL)),
    );
    if adaptive {
        source
            .chunks_exact(QUAD_PATCH_EDGES as usize)
            .enumerate()
            .map(|(p, edges)| {
                let level = edges
                    .iter()
                    .map(|&f| f32::from_bits(f))
                    .fold(min_level, f32::max)
                    .min(max_level);
                (p as u32, patch_segments(level))
            })
            .collect()
    } else {
        let segments = patch_segments(max_level);
        source.iter().map(|&p| (p, segments)).collect()
    }
}

/// The packed patch and segment fields to add to the compact grid's local indices, and
/// the highest effective index. The full list is used when the result cannot fit in i32.
pub(crate) fn patch_grid_vertex_offset(patch: u32, segments: u32) -> Option<(i32, u32)> {
    let base = shader::quad_patch_vertex(patch, segments, 0, 0);
    let maximum = shader::quad_patch_vertex(patch, segments, segments, segments);
    i32::try_from(maximum).ok()?;
    Some((base as i32, maximum))
}

fn quad_grid_cells(
    segments: u32,
    vertex: impl Fn(u32, u32) -> u32 + Copy,
) -> impl Iterator<Item = [u32; 6]> {
    (0..segments).flat_map(move |j| {
        (0..segments).map(move |i| {
            let (a, b) = (vertex(j, i), vertex(j, i + 1));
            let (c, d) = (vertex(j + 1, i + 1), vertex(j + 1, i));
            [a, b, c, a, c, d]
        })
    })
}

/// The shared 16-bit indices contain only the six-bit column and row. The draw supplies
/// the packed patch number and segment count through Vulkan's signed vertex offset.
pub(crate) fn quad_grid_template(segments: u32) -> impl Iterator<Item = [u16; 6]> {
    quad_grid_cells(segments, |j, i| shader::quad_patch_vertex(0, 1, j, i))
        .map(|cell| cell.map(|index| index as u16))
}

/// The index list of quad patches `patches` into `source`: with `quad`, each grid square as
/// two triangles, (0,0) (1,0) (1,1) and (0,0) (1,1) (0,1), the corner order of an
/// untessellated patch (`shader::quad_patch_vertex`); else three corners a patch
pub(crate) fn patch_grid(patches: &[(u32, u32)], quad: bool, source: &mut Vec<u32>) {
    source.clear();
    if quad {
        for &(p, segments) in patches {
            let vertex = |j, i| shader::quad_patch_vertex(p, segments, j, i);
            for cell in quad_grid_cells(segments, vertex) {
                source.extend_from_slice(&cell);
            }
        }
    } else {
        source.extend(
            patches
                .iter()
                .flat_map(|&(p, _)| (0..3).map(move |k| p.wrapping_mul(3).wrapping_add(k))),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quad_grid_template_preserves_the_ordered_packed_indices() {
        let mut reference = Vec::new();
        for segments in 1..=MAX_PATCH_SEGMENTS {
            let template: Vec<_> = quad_grid_template(segments).flatten().collect();
            assert_eq!(template.len() as u32, segments * segments * 6);
            for (position, cell) in template.chunks_exact(6).enumerate() {
                let row = position as u16 / segments as u16;
                let column = position as u16 % segments as u16;
                let a = row * 64 + column;
                assert_eq!(cell, [a, a + 1, a + 65, a, a + 65, a + 64]);
            }
            for patch in [0, 1, 127, 0x3fff, 0x4000, 0x7fff, 0x8000, u32::MAX] {
                patch_grid(&[(patch, segments)], true, &mut reference);
                let maximum = reference.iter().copied().max().unwrap();
                match patch_grid_vertex_offset(patch, segments) {
                    Some((offset, effective_maximum)) => {
                        assert_eq!(maximum, effective_maximum);
                        assert!(i32::try_from(maximum).is_ok());
                        assert!(template
                            .iter()
                            .map(|&index| u32::from(index) + offset as u32)
                            .eq(reference.iter().copied()));
                    }
                    None => assert!(i32::try_from(maximum).is_err()),
                }
            }
        }
    }

    #[test]
    fn patch_levels_round_up_and_saturate_without_overflow() {
        for (level, expected) in [
            (-1.0, 1),
            (-0.0, 1),
            (0.0, 1),
            (0.25, 2),
            (1.0, 2),
            (1.25, 3),
            ((MAX_PATCH_SEGMENTS - 2) as f32, MAX_PATCH_SEGMENTS - 1),
            ((MAX_PATCH_SEGMENTS - 2) as f32 + 0.25, MAX_PATCH_SEGMENTS),
            ((MAX_PATCH_SEGMENTS - 1) as f32, MAX_PATCH_SEGMENTS),
            (MAX_PATCH_SEGMENTS as f32, MAX_PATCH_SEGMENTS),
            (u32::MAX as f32, MAX_PATCH_SEGMENTS),
            (f32::MAX, MAX_PATCH_SEGMENTS),
            (f32::INFINITY, MAX_PATCH_SEGMENTS),
            (f32::NEG_INFINITY, 1),
            (f32::NAN, 1),
        ] {
            assert_eq!(patch_segments(level), expected, "level {level}");
        }
    }
}
