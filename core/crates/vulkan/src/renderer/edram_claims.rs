// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The renderer's images as readings of one EDRAM (`frey_gpu::edram::tiles`). Before an image
//! is drawn into or resolved from, the tiles it covers are claimed. Tiles a clear filled come
//! as a clear of the image inside its next pass; tiles another image holds are drawn from
//! that image into this one (`edram_transfer`). Nothing is copied while a surface is only
//! used through one image.

use ash::vk;
use frey_gpu::bus::GpuBus;
use frey_gpu::edram::format::{ColorFormat, DepthFormat};
use frey_gpu::edram::tiles::{Access, Load, Planes};
use frey_gpu::edram::{Rect, SampleSize, Samples, Surface};

use super::attachment_clear::{PendingClear, PendingDepthClear};
use super::{
    attachment_sync, primitive, DepthKey, DrawRasterPlan, DrawSetup, PassEnd, TargetKey,
    VulkanRenderer, DEPTH_FLOAT, DEPTH_LAYOUT, MAX_TARGETS,
};
use crate::edram_transfer::{fill_colour_value, fill_depth_value, Reading, Source, COLOUR_FORMATS};
use crate::geometry_state::reg;
use crate::shader::ALPHA_FUNCTION_ALWAYS;
use crate::slot_descriptors::ImageBindings;
use crate::xenos_formats::{
    stencil_states, DEPTH_ENABLE, DEPTH_WRITE, STENCIL_BACKFACE, STENCIL_ENABLE,
};

/// An image that holds EDRAM bits
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Holder {
    Colour(TargetKey),
    Depth(DepthKey),
}

/// The image format class of 2:10:10:10 and its float form (`format_class`)
const CLASS_10_10_10: u32 = 3;
const FORMAT_8_8_8_8: u32 = 0;
const FORMAT_2_10_10_10: u32 = 2;
const FORMAT_2_10_10_10_FLOAT: u32 = 3;

/// RB_COLOR_MASK: four write bits a target
const COLOR_MASK_BITS: u32 = 4;
const COLOR_MASK_CHANNELS: u32 = 0xF;

/// The red channel's bit of a target's write mask
const COLOR_MASK_RED: u32 = 1;

/// Bits of `PassClaim::written` an attachment
const WRITTEN_BITS: u32 = 2;

/// reg::RB_STENCILREFMASK STENCILWRITEMASK (bits 16-23)
const STENCIL_WRITE_MASK_SHIFT: u32 = 16;
const STENCIL_WRITE_MASK: u32 = 0xFF;
/// reg::RB_STENCILREFMASK: the reference value
const STENCIL_REFERENCE: u32 = 0xFF;
/// RB_DEPTH_INFO: the depth format's bit
const DEPTH_FORMAT_SHIFT: u32 = 16;

/// What a draw needs of EDRAM, or what the open pass has claimed for its draws
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct PassClaim {
    /// Planes of the words of bound colour targets written, `WRITTEN_BITS` bits
    /// (`Planes::bits`) each by attachment
    pub(super) written: u32,
    /// Planes of the depth buffer used, and those of them written
    pub(super) depth: Planes,
    pub(super) depth_written: Planes,
    /// Image rows from the top
    pub(super) rows: u32,
}

/// `depth_planes` of the last RB_DEPTHCONTROL and the faces' reg::RB_STENCILREFMASK
pub(super) struct DepthPlanesMemo {
    state: Option<[u32; 3]>,
    planes: (Planes, Planes),
}

impl Default for DepthPlanesMemo {
    fn default() -> Self {
        Self {
            state: None,
            planes: (Planes::NONE, Planes::NONE),
        }
    }
}

/// What an open pass has claimed, and the spans of tiles claimed for it (by attachment,
/// the depth buffer last; None for one not written or not tracked)
#[derive(Clone, Copy)]
pub(super) struct ClaimedPass {
    claim: PassClaim,
    spans: [Option<(Holder, (u32, u32), Access)>; MAX_TARGETS + 1],
}

impl ClaimedPass {
    /// Whether the pass has all `need` asks for
    pub(super) fn covers(&self, need: &PassClaim) -> bool {
        self.claim.covers(need)
    }
}

impl PassClaim {
    /// Whether a pass that claimed `self` has all `need` asks for
    pub(super) fn covers(&self, need: &PassClaim) -> bool {
        need.written & !self.written == 0
            && self.depth.contains(need.depth)
            && self.depth_written.contains(need.depth_written)
            && need.rows <= self.rows
    }

    fn joined(self, other: PassClaim) -> PassClaim {
        PassClaim {
            written: self.written | other.written,
            depth: self.depth.with(other.depth),
            depth_written: self.depth_written.with(other.depth_written),
            rows: self.rows.max(other.rows),
        }
    }
}

/// Counters for the report (`edram_report_line`)
#[derive(Default)]
pub(super) struct Counts {
    /// Claims that changed who holds tiles
    claims: u64,
    /// Tiles taken as a clear of the claiming image, and their pixels
    fills: u64,
    fill_pixels: u64,
    /// Draws from one image into another, and their pixels
    loads: u64,
    load_pixels: u64,
    /// Of those, loads of stencil, and loads of stencil drawn a bit at a time
    stencil_loads: u64,
    stencil_bit_loads: u64,
    /// Clears that touched no image
    clears_as_fills: u64,
    /// Rectangle draws taken as clears and not drawn
    clear_draws: u64,
    /// Clears with tiles partly covered: done on the image
    clears_on_image: u64,
    /// Loads not done, and their pixels: the tiles' place was another surface's, laid out
    /// or encoded another way (`carries`)
    not_carried: u64,
    not_carried_pixels: u64,
    /// Tile planes whose bits were lost
    lost: u64,
    /// Uses of hardware MSAA images (not tracked)
    untracked: u64,
}

/// RB_DEPTHCONTROL ZFUNC (bits 4-6)
const DEPTH_FUNC_SHIFT: u32 = 4;
const FUNC_MASK: u32 = 7;

fn depth_always(control: u32) -> bool {
    (control >> DEPTH_FUNC_SHIFT) & FUNC_MASK == vk::CompareOp::ALWAYS.as_raw() as u32
}

fn back_mask_of(control: u32, front_mask: u32, back_mask: u32) -> u32 {
    if control & STENCIL_BACKFACE != 0 {
        back_mask
    } else {
        front_mask
    }
}

/// The planes of the depth buffer a draw uses and writes, from RB_DEPTHCONTROL `control` and
/// the faces' reg::RB_STENCILREFMASK. Depth is used when Z_ENABLE compares (not ALWAYS) or writes
/// (Z_WRITE_ENABLE). Stencil is used when STENCIL_ENABLE and a face compares (not ALWAYS) or
/// writes: its write mask lets bits through and one of its operations is not KEEP
pub(super) fn depth_planes(control: u32, front_mask: u32, back_mask: u32) -> (Planes, Planes) {
    let mut used = Planes::NONE;
    let mut written = Planes::NONE;
    if control & DEPTH_ENABLE != 0 {
        if control & DEPTH_WRITE != 0 {
            used = used.with(Planes::HIGH24);
            written = written.with(Planes::HIGH24);
        } else if !depth_always(control) {
            used = used.with(Planes::HIGH24);
        }
    }
    if control & STENCIL_ENABLE != 0 {
        let (front, back) = stencil_states(control);
        let back_mask = back_mask_of(control, front_mask, back_mask);
        let writes = |state: vk::StencilOpState, mask: u32| {
            (mask >> STENCIL_WRITE_MASK_SHIFT) & STENCIL_WRITE_MASK != 0
                && [state.fail_op, state.pass_op, state.depth_fail_op]
                    .iter()
                    .any(|&op| op != vk::StencilOp::KEEP)
        };
        let compares =
            front.compare_op != vk::CompareOp::ALWAYS || back.compare_op != vk::CompareOp::ALWAYS;
        if writes(front, front_mask) || writes(back, back_mask) {
            used = used.with(Planes::LOW8);
            written = written.with(Planes::LOW8);
        } else if compares {
            used = used.with(Planes::LOW8);
        }
    }
    (used, written)
}

/// The planes a draw writes at every sample it covers, whatever was there: both tests pass
/// always, depth is written, stencil is replaced whole (REPLACE or ZERO through a full mask)
pub(super) fn overwritten_planes(control: u32, front_mask: u32, back_mask: u32) -> Planes {
    let (front, back) = stencil_states(control);
    let depth_passes = control & DEPTH_ENABLE == 0 || depth_always(control);
    let stencil_passes = control & STENCIL_ENABLE == 0
        || (front.compare_op == vk::CompareOp::ALWAYS && back.compare_op == vk::CompareOp::ALWAYS);
    if !depth_passes || !stencil_passes {
        return Planes::NONE;
    }
    let mut planes = Planes::NONE;
    if control & DEPTH_ENABLE != 0 && control & DEPTH_WRITE != 0 {
        planes = planes.with(Planes::HIGH24);
    }
    if control & STENCIL_ENABLE != 0 {
        let back_mask = back_mask_of(control, front_mask, back_mask);
        let replaces = |state: vk::StencilOpState, mask: u32| {
            (mask >> STENCIL_WRITE_MASK_SHIFT) & STENCIL_WRITE_MASK == STENCIL_WRITE_MASK
                && matches!(state.pass_op, vk::StencilOp::REPLACE | vk::StencilOp::ZERO)
        };
        if replaces(front, front_mask) && replaces(back, back_mask) {
            planes = planes.with(Planes::LOW8);
        }
    }
    planes
}

/// The planes of a colour target's words a draw through write mask `channels` changes. An
/// 8:8:8:8 word keeps red in bits 7-0, where a depth buffer has its stencil: titles write
/// stencil through red alone, and the depth of those words must stay exactly what it was (it
/// is kept finer than 24 bits, and would come back rounded from a trip through the word)
fn written_planes(format: u32, channels: u32) -> Planes {
    if channels == 0 {
        return Planes::NONE;
    }
    if ColorFormat::bits_field(format) != FORMAT_8_8_8_8 {
        return Planes::WORD;
    }
    let low = if channels & COLOR_MASK_RED != 0 {
        Planes::LOW8
    } else {
        Planes::NONE
    };
    let high = if channels & !COLOR_MASK_RED != 0 {
        Planes::HIGH24
    } else {
        Planes::NONE
    };
    low.with(high)
}

fn guest_samples(msaa: u32) -> Samples {
    Samples::from_field(msaa).unwrap_or(Samples::One)
}

fn colour_surface(key: TargetKey, format: u32) -> Surface {
    Surface {
        base: key.base,
        pitch: key.pitch,
        samples: guest_samples(key.msaa),
        size: ColorFormat::from_field(format).map_or(SampleSize::Bits32, ColorFormat::sample_size),
        depth: false,
    }
}

pub(super) fn depth_surface(key: DepthKey) -> Surface {
    Surface {
        base: key.0,
        pitch: key.1,
        samples: guest_samples(key.3),
        size: SampleSize::Bits32,
        depth: true,
    }
}

/// `rows` of `surface`, no further than the end of EDRAM: a surface does not wrap round onto
/// the tiles of others
fn rows_within_edram(surface: &Surface, rows: u32) -> u32 {
    let tile_rows = (frey_gpu::edram::TILES - surface.base % frey_gpu::edram::TILES)
        / surface.tiles_across().max(1);
    rows.min(tile_rows * surface.rows_per_tile())
}

/// PA_CL_CLIP_CNTL: the six user clip planes' enables
const USER_CLIP_PLANES: u32 = 0x3F;

/// Colour attachments (a bit each) a draw writes whole within `rects`, in their images' pixels
pub(super) struct ColourOverwrite {
    attachments: u32,
    rects: Vec<Rect>,
}

impl ColourOverwrite {
    /// The tiles of `attachment`'s `surface` written at every sample
    fn whole_tiles(&self, attachment: usize, surface: &Surface) -> Vec<u32> {
        if self.attachments & (1 << attachment) == 0 {
            return Vec::new();
        }
        self.rects
            .iter()
            .flat_map(|rect| {
                let bottom = rows_within_edram(surface, rect.y.saturating_add(rect.height));
                surface.whole_tiles(Rect {
                    height: bottom.saturating_sub(rect.y),
                    ..*rect
                })
            })
            .collect()
    }
}

/// `rect` of `to`, loaded from the image of `from`, with the rows past the end of EDRAM. A
/// surface taller than what is left of EDRAM has no tiles for its last rows, and its image
/// keeps them for itself. A title that draws there all the same (Fable II: a 720-row depth
/// pass over 592 rows of EDRAM, read back whole) expects them to follow the rows above: a
/// load that reaches the last row of tiles goes on down from the same source, as far as both
/// images go
fn with_rows_past_edram(
    to: &Surface,
    from: &Surface,
    rect: vk::Rect2D,
    to_height: u32,
    from_height: u32,
) -> vk::Rect2D {
    let end = rows_within_edram(to, u32::MAX);
    let bottom = rect.offset.y as u32 + rect.extent.height;
    if bottom != end || to_height <= end {
        return rect;
    }
    // The source's rows of tiles start this many above (below, if negative) those of `to`
    let across = i64::from(to.tiles_across().max(1));
    let above = (i64::from(to.base) - i64::from(from.base)) / across;
    let from_tile_rows = i64::from(from_height / from.rows_per_tile());
    let reach = (from_tile_rows - above).max(0) * i64::from(to.rows_per_tile());
    let bottom = i64::from(to_height).min(reach).max(i64::from(bottom)) as u32;
    vk::Rect2D {
        extent: vk::Extent2D {
            height: bottom - rect.offset.y as u32,
            ..rect.extent
        },
        ..rect
    }
}

/// `rect` of `surface` without the rows past the end of EDRAM
fn rect_within_edram(surface: &Surface, rect: vk::Rect2D) -> Rect {
    let rect = edram_rect(rect);
    let bottom = rows_within_edram(surface, rect.y.saturating_add(rect.height));
    Rect {
        height: bottom.saturating_sub(rect.y),
        ..rect
    }
}

/// Whether `to`, reading tiles `from` holds, sees what `from` put there. The tiles lie the
/// same way in both (as many across, rows starting at the same tiles, samples of one size)
/// and the surfaces are both colour (a word stays as it is when its format changes: Halo
/// Reach lights debris into 2:10:10:10 float, then draws the rest of the scene over the same
/// tiles as 8:8:8:8), both depth, or depth and 8:8:8:8 colour (titles clear one through the
/// other). Any other pair is one surface's place taken for another: on the console its bits
/// would come out as scattered pieces, and no title draws from that
fn carries(to: &Reading, from: &Reading) -> bool {
    let (a, b) = (&to.surface, &from.surface);
    let across = a.tiles_across();
    let apart = a.base.abs_diff(b.base);
    let laid_alike = across == b.tiles_across() && a.size == b.size && apart % across.max(1) == 0;
    let bits_alike = match (a.depth, b.depth) {
        (true, true) | (false, false) => true,
        (false, true) => ColorFormat::bits_field(to.format) == FORMAT_8_8_8_8,
        (true, false) => ColorFormat::bits_field(from.format) == FORMAT_8_8_8_8,
    };
    laid_alike && bits_alike
}

fn vk_rect(rect: Rect) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D {
            x: rect.x as i32,
            y: rect.y as i32,
        },
        extent: vk::Extent2D {
            width: rect.width,
            height: rect.height,
        },
    }
}

pub(super) fn edram_rect(rect: vk::Rect2D) -> Rect {
    Rect {
        x: rect.offset.x.max(0) as u32,
        y: rect.offset.y.max(0) as u32,
        width: rect.extent.width,
        height: rect.extent.height,
    }
}

fn pixels(rects: &[vk::Rect2D]) -> u64 {
    rects
        .iter()
        .map(|r| u64::from(r.extent.width) * u64::from(r.extent.height))
        .sum()
}

fn depth_aspects(planes: Planes) -> vk::ImageAspectFlags {
    let mut aspects = vk::ImageAspectFlags::empty();
    if planes.contains(Planes::HIGH24) {
        aspects |= vk::ImageAspectFlags::DEPTH;
    }
    if planes.contains(Planes::LOW8) {
        aspects |= vk::ImageAspectFlags::STENCIL;
    }
    aspects
}

impl VulkanRenderer {
    /// The format field colour image `key` holds its values as
    fn colour_format(&self, key: TargetKey) -> u32 {
        if key.format != CLASS_10_10_10 {
            return key.format;
        }
        if self.targets.get(&key).is_some_and(|t| t.has_float10) {
            FORMAT_2_10_10_10_FLOAT
        } else {
            FORMAT_2_10_10_10
        }
    }

    /// `holder`'s image as a reading of EDRAM
    fn edram_reading(&self, holder: Holder) -> Reading {
        match holder {
            Holder::Colour(key) => {
                let format = self.colour_format(key);
                Reading {
                    surface: colour_surface(key, format),
                    format,
                }
            }
            Holder::Depth(key) => Reading {
                surface: depth_surface(key),
                format: self
                    .depth_targets
                    .get(&key)
                    .is_some_and(|target| target.float_depth) as u32,
            },
        }
    }

    /// `key`, or the surface without MSAA twice as wide at the same place when `key` is a 4x
    /// surface and that wide surface has an image (colour, or depth at RB_DEPTH_INFO's base),
    /// with the scale from the draw's pixels to that image's. `colour` false: `key` is a
    /// depth-only draw's surface, which any wide 32-bit colour image at its place stands for
    pub(super) fn wide_twin(
        &self,
        bus: &mut dyn GpuBus,
        key: TargetKey,
        colour: bool,
    ) -> (TargetKey, u32) {
        if key.msaa != super::MSAA_4X_SAMPLES
            || key.samples > 1
            || env_once!("FREY_NO_WIDE_TWIN").is_some()
        {
            return (key, 1);
        }
        let wide = TargetKey {
            pitch: key.pitch * 2,
            msaa: 0,
            ..key
        };
        let depth_base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
        let colour_image = if colour {
            self.targets.contains_key(&wide)
        } else {
            self.targets.keys().any(|candidate| {
                candidate.base == wide.base
                    && candidate.pitch == wide.pitch
                    && candidate.samples == 1
                    && candidate.msaa == 0
                    && !crate::xenos_formats::is_64bit_color_format(candidate.format)
            })
        };
        if colour_image
            || self
                .depth_targets
                .contains_key(&(depth_base, wide.pitch, 1, 0))
        {
            (wide, 2)
        } else {
            (key, 1)
        }
    }

    /// The rectangles a depth-only rectangle list writes whole and the planes it writes so
    /// (`overwritten_planes`), in the image's pixels at `scale`, within `scissor`. None when
    /// the draw is not such a clear
    pub(super) fn rectangles_overwrite(
        bus: &mut dyn GpuBus,
        draw: &super::Draw,
        scissor: vk::Rect2D,
        scale: u32,
    ) -> Option<(Vec<Rect>, Planes)> {
        let r = bus.registers();
        if r.get(reg::PA_CL_CLIP_CNTL) & super::CLIP_DISABLE == 0 {
            return None;
        }
        let planes = overwritten_planes(
            r.get(reg::RB_DEPTHCONTROL),
            r.get(reg::RB_STENCILREFMASK),
            r.get(reg::RB_STENCILREFMASK_BF),
        );
        if planes.is_empty() {
            return None;
        }
        let (wx, wy) = if r.get(reg::PA_SU_SC_MODE_CNTL) & super::VTX_WINDOW_OFFSET_ENABLE != 0 {
            crate::xenos_formats::window_offset(r.get(reg::PA_SC_WINDOW_OFFSET))
        } else {
            (0, 0)
        };
        let rectangles = crate::resolve_rect::rectangles(bus, draw).ok()?;
        let (left, top) = (
            scissor.offset.x.max(0) as u32,
            scissor.offset.y.max(0) as u32,
        );
        let (right, bottom) = (left + scissor.extent.width, top + scissor.extent.height);
        let place = |value: i32, offset: i32, low: u32, high: u32| {
            (((value + offset).max(0) as u32).saturating_mul(scale)).clamp(low, high)
        };
        let rects = rectangles
            .into_iter()
            .filter_map(|[l, t, r, b]| {
                let (l, r) = (place(l, wx, left, right), place(r, wx, left, right));
                let (t, b) = (place(t, wy, top, bottom), place(b, wy, top, bottom));
                (r > l && b > t).then_some(Rect {
                    x: l,
                    y: t,
                    width: r - l,
                    height: b - t,
                })
            })
            .collect::<Vec<Rect>>();
        (!rects.is_empty()).then_some((rects, planes))
    }

    /// The colour attachments a rectangle list writes whole and where: every channel of every
    /// pixel of the rectangles, whatever was there. What EDRAM held under them is not wanted
    pub(super) fn colour_overwrite(
        bus: &mut dyn GpuBus,
        draw: &super::Draw,
        setup: &DrawSetup<'_>,
        plan: &DrawRasterPlan,
    ) -> Option<ColourOverwrite> {
        let control = &setup.control;
        if draw.primitive() != primitive::RECTANGLE_LIST
            || plan.empty_scissor
            || control.alpha_to_coverage
            || control.alpha_function != ALPHA_FUNCTION_ALWAYS
        {
            return None;
        }
        let state = &plan.pipeline.blend_state;
        let attachments = (0..MAX_TARGETS as u32)
            .filter(|&index| {
                let mask = plan.color_mask >> (COLOR_MASK_BITS * index) & COLOR_MASK_CHANNELS;
                mask == COLOR_MASK_CHANNELS
                    && setup.shaders.pixel.colors & (1 << index) != 0
                    && state.blend[index as usize] == 0
            })
            .fold(0, |attachments, index| attachments | 1 << index);
        let r = bus.registers();
        let tests = DEPTH_ENABLE | STENCIL_ENABLE;
        if attachments == 0
            || r.get(reg::RB_DEPTHCONTROL) & tests != 0
            || r.get(reg::PA_CL_CLIP_CNTL) & USER_CLIP_PLANES != 0
            || crate::shader_analysis::may_discard(draw.pixel_shader)
        {
            return None;
        }
        let scissor = plan.scissor;
        let (left, top) = (
            scissor.offset.x.max(0) as u32,
            scissor.offset.y.max(0) as u32,
        );
        let (right, bottom) = (left + scissor.extent.width, top + scissor.extent.height);
        let rects = crate::resolve_rect::rectangle_positions(bus, draw)
            .ok()?
            .iter()
            .filter_map(|corners| {
                let [l, t, r, b] = plan
                    .projection
                    .covered_pixels(corners, control.clip_disabled)?;
                let (l, r) = (l.max(left), r.min(right));
                let (t, b) = (t.max(top), b.min(bottom));
                (r > l && b > t).then(|| Rect {
                    x: l,
                    y: t,
                    width: r - l,
                    height: b - t,
                })
            })
            .collect::<Vec<_>>();
        (!rects.is_empty()).then_some(ColourOverwrite { attachments, rects })
    }

    /// A depth-only rectangle list that writes one word over whole tiles is a title's clear:
    /// its tiles are noted as filled, as a resolve's clear does, and the draw is left out.
    /// Whoever uses the tiles next clears its own image; another reading of them (Fable II
    /// clears its 2x scene depth through a 4x surface, and colour through depth) costs no
    /// load. False when the draw is to be drawn
    pub(super) fn clear_draw_as_fill(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &super::Draw,
        depth_key: DepthKey,
        scissor: vk::Rect2D,
        scale: u32,
    ) -> bool {
        let Some((rects, planes)) = Self::rectangles_overwrite(bus, draw, scissor, scale) else {
            return false;
        };
        let r = bus.registers();
        let control = r.get(reg::RB_DEPTHCONTROL);
        let offsets = super::POLY_OFFSET_FRONT_ENABLE | super::POLY_OFFSET_BACK_ENABLE;
        if r.get(reg::PA_SU_SC_MODE_CNTL) & offsets != 0 {
            return false;
        }
        // The stencil the faces leave: the same for both, or it is no single word
        let (front, back) = stencil_states(control);
        let front_mask = r.get(reg::RB_STENCILREFMASK);
        let back_mask = back_mask_of(control, front_mask, r.get(reg::RB_STENCILREFMASK_BF));
        let left = |state: vk::StencilOpState, mask: u32| match state.pass_op {
            vk::StencilOp::ZERO => 0,
            _ => (mask & STENCIL_REFERENCE) as u8,
        };
        let stencil = left(front, front_mask);
        if planes.contains(Planes::LOW8) && stencil != left(back, back_mask) {
            return false;
        }
        let floating = (r.get(reg::RB_DEPTH_INFO) >> DEPTH_FORMAT_SHIFT) & 1;
        let depth = if planes.contains(Planes::HIGH24) {
            match crate::resolve_rect::rectangles_depth(bus, draw) {
                Ok(depth) => depth,
                Err(_) => return false,
            }
        } else {
            0.0
        };
        let word = DepthFormat::from_field(floating).encode(depth, stencil);
        let surface = depth_surface(depth_key);
        let mut tiles = Vec::new();
        let mut spans = Vec::new();
        for rect in rects {
            let bottom = rows_within_edram(&surface, rect.y.saturating_add(rect.height));
            let rect = Rect {
                height: bottom.saturating_sub(rect.y),
                ..rect
            };
            if !surface.covers_whole_tiles(rect) {
                return false;
            }
            match surface.whole_span(rect) {
                Some(span) => spans.push(span),
                None => tiles.extend(surface.whole_tiles(rect)),
            }
        }
        if tiles.is_empty() && spans.is_empty() {
            return false;
        }
        let count = tiles.len() + spans.iter().map(|span| span.1 as usize).sum::<usize>();
        let mut refused = self.edram.fill(tiles, planes, word);
        for span in spans {
            refused.extend(self.edram.fill_span(span, planes, word));
        }
        self.check_pass_claim();
        if !refused.is_empty() {
            // The rest is filled, and the draw overwrites it all the same
            return false;
        }
        self.edram_counts.clear_draws += 1;
        if super::debug().log_edram == Some(self.frames) {
            eprintln!(
                "edram clear draw: {depth_key:?} planes {} word {word:08X} tiles {count}",
                planes.bits()
            );
        }
        true
    }

    /// What this draw needs of EDRAM in a pass on `bound`, down to row `bottom`. `planes`
    /// keeps the depth planes of the last depth and stencil state: most draws repeat it
    pub(super) fn edram_need(
        planes: &mut DepthPlanesMemo,
        bus: &mut dyn GpuBus,
        bound: &[Option<TargetKey>; MAX_TARGETS],
        color_mask: u32,
        exported: u32,
        bottom: u32,
    ) -> PassClaim {
        let mut written = 0;
        for (attachment, key) in bound.iter().flatten().enumerate() {
            let attachment = attachment as u32;
            let channels = (color_mask >> (COLOR_MASK_BITS * attachment)) & COLOR_MASK_CHANNELS;
            if exported & (1 << attachment) != 0 {
                let planes = written_planes(key.format, channels);
                written |= planes.bits() << (WRITTEN_BITS * attachment);
            }
        }
        let r = bus.registers();
        let state = [
            r.get(reg::RB_DEPTHCONTROL),
            r.get(reg::RB_STENCILREFMASK),
            r.get(reg::RB_STENCILREFMASK_BF),
        ];
        if planes.state != Some(state) {
            planes.state = Some(state);
            planes.planes = depth_planes(state[0], state[1], state[2]);
        }
        let (depth, depth_written) = planes.planes;
        PassClaim {
            written,
            depth,
            depth_written,
            rows: bottom,
        }
    }

    /// Claims what a draw `need`s for the pass on `bound` and `depth_key`, with what the pass
    /// claimed before when it is still open (`same_pass`). `overwrite`: rectangles of the
    /// depth image the draw writes whole in the planes given (not loaded); `colours`: the same
    /// of the colour images. Loads end the open pass; the images exist with the rows needed
    #[allow(clippy::too_many_arguments)]
    pub(super) fn claim_pass(
        &mut self,
        bus: &mut dyn GpuBus,
        bound: &[Option<TargetKey>; MAX_TARGETS],
        depth_key: DepthKey,
        need: PassClaim,
        overwrite: Option<(Vec<Rect>, Planes)>,
        colours: Option<ColourOverwrite>,
        same_pass: bool,
    ) -> Result<(), String> {
        let claim = match self.pass_claim {
            Some(before) if same_pass => before.claim.joined(need),
            _ => need,
        };
        let mut spans = [None; MAX_TARGETS + 1];
        let mut loads = Vec::new();
        let mut lost = 0;
        for (attachment, key) in bound.iter().flatten().enumerate() {
            let planes = Planes::from_bits(claim.written >> (WRITTEN_BITS * attachment as u32));
            if planes.is_empty() {
                continue;
            }
            if key.samples > 1 {
                self.edram_counts.untracked += 1;
                continue;
            }
            // The values the draw writes are of its own format (`has_float10` follows below
            // in the draw; the loads need it now)
            if key.format == CLASS_10_10_10 {
                let float10 = (self.control.float10_targets >> attachment) & 1 != 0;
                let unorm = (self.control.unorm_targets >> attachment) & 1 != 0;
                if let Some(target) = self.targets.get_mut(key) {
                    target.has_float10 = float10 || (target.has_float10 && !unorm);
                }
            }
            let surface = colour_surface(*key, self.colour_format(*key));
            let span = surface.span(rows_within_edram(&surface, claim.rows));
            let access = Access::word_changing(planes);
            spans[attachment] = Some((Holder::Colour(*key), span, access));
            let whole = colours.as_ref().map_or(Vec::new(), |colours| {
                colours.whole_tiles(attachment, &surface)
            });
            let claimed =
                self.edram
                    .claim_span(Holder::Colour(*key), span, access, &whole, Planes::WORD);
            lost += claimed.lost.len();
            loads.extend(claimed.loads);
        }
        if !claim.depth.is_empty() {
            if depth_key.2 > 1 {
                self.edram_counts.untracked += 1;
            } else {
                let floating = bus.registers().get(reg::RB_DEPTH_INFO) & DEPTH_FLOAT != 0;
                if let Some(target) = self.depth_targets.get_mut(&depth_key) {
                    target.float_depth = floating;
                }
                let surface = depth_surface(depth_key);
                let (whole, overwritten) = match &overwrite {
                    Some((rects, planes)) => (
                        rects
                            .iter()
                            .flat_map(|&rect| surface.whole_tiles(rect))
                            .collect::<Vec<u32>>(),
                        *planes,
                    ),
                    None => (Vec::new(), Planes::NONE),
                };
                let span = surface.span(rows_within_edram(&surface, claim.rows));
                let access = Access::planes(claim.depth, claim.depth_written);
                spans[MAX_TARGETS] = Some((Holder::Depth(depth_key), span, access));
                let claimed = self.edram.claim_span(
                    Holder::Depth(depth_key),
                    span,
                    access,
                    &whole,
                    overwritten,
                );
                lost += claimed.lost.len();
                loads.extend(claimed.loads);
            }
        }
        self.note_lost(lost);
        if !loads.is_empty() {
            if super::debug().log_edram == Some(self.frames) {
                eprintln!(
                    "edram claim: draw {} pass {:?} depth {:?} rows {} written {:b} depth planes {} written {}",
                    self.draws,
                    bound
                        .iter()
                        .flatten()
                        .map(|key| (key.base, key.pitch, key.format, key.msaa))
                        .collect::<Vec<_>>(),
                    depth_key,
                    claim.rows,
                    claim.written,
                    claim.depth.bits(),
                    claim.depth_written.bits(),
                );
            }
            self.run_loads(loads, claim.rows)?;
        }
        self.pass_claim = Some(ClaimedPass { claim, spans });
        Ok(())
    }

    /// Claims `rect` of colour image `key` for reading (a resolve's source)
    pub(super) fn claim_colour_read(
        &mut self,
        key: TargetKey,
        rect: vk::Rect2D,
    ) -> Result<(), String> {
        if key.samples > 1 {
            self.edram_counts.untracked += 1;
            return Ok(());
        }
        let surface = colour_surface(key, self.colour_format(key));
        let claimed = self.claim_rect(Holder::Colour(key), &surface, rect, Access::word(false));
        self.check_pass_claim();
        self.note_lost(claimed.lost.len());
        self.run_loads(claimed.loads, super::rect_bottom(rect))
    }

    /// After a claim or a fill outside the pass: the open pass's claim is forgotten unless
    /// the tracker would find nothing to do for each of its surfaces (`Tiles::stands`). A
    /// resolve reading the pass's own image, or a clear of other tiles, leaves it
    fn check_pass_claim(&mut self) {
        let stands = self.pass_claim.is_some_and(|claimed| {
            claimed
                .spans
                .iter()
                .flatten()
                .all(|&(holder, span, access)| self.edram.stands(holder, span, access))
        });
        if !stands {
            self.pass_claim = None;
        }
    }

    /// Claims the tiles `rect` of `surface` touches for `holder`. A rectangle over the whole
    /// width (a resolve, a clear) is a span of tiles: claimed again with nothing changed, it
    /// walks none (`Tiles::claim_span`)
    fn claim_rect(
        &mut self,
        holder: Holder,
        surface: &Surface,
        rect: vk::Rect2D,
        access: Access,
    ) -> frey_gpu::edram::tiles::Claim<Holder> {
        let rect = rect_within_edram(surface, rect);
        match surface.rect_span(rect) {
            Some(span) => self
                .edram
                .claim_span(holder, span, access, &[], Planes::NONE),
            None => self
                .edram
                .claim(holder, surface.rect_tiles(rect), access, &[], Planes::NONE),
        }
    }

    /// Colour image `key`'s surface in EDRAM as it is read now
    pub(super) fn colour_surface_of(&self, key: TargetKey) -> Surface {
        colour_surface(key, self.colour_format(key))
    }

    /// Claims the tiles `rect` of colour image `key` touches for writing (a clear done on
    /// the image)
    pub(super) fn claim_colour_write(
        &mut self,
        key: TargetKey,
        rect: vk::Rect2D,
    ) -> Result<(), String> {
        if key.samples > 1 {
            self.edram_counts.untracked += 1;
            return Ok(());
        }
        let surface = self.colour_surface_of(key);
        self.target_rows(key, super::rect_bottom(rect))?;
        let claimed = self.claim_rect(Holder::Colour(key), &surface, rect, Access::word(true));
        self.check_pass_claim();
        self.note_lost(claimed.lost.len());
        self.run_loads(claimed.loads, super::rect_bottom(rect))
    }

    /// Claims `rect` of depth image `key` for reading its depth (a depth resolve: the stencil
    /// is not read, and stays where it is)
    pub(super) fn claim_depth_read(
        &mut self,
        key: DepthKey,
        rect: vk::Rect2D,
    ) -> Result<(), String> {
        if key.2 > 1 {
            self.edram_counts.untracked += 1;
            return Ok(());
        }
        let claimed = self.claim_rect(
            Holder::Depth(key),
            &depth_surface(key),
            rect,
            Access::planes(Planes::WORD, Planes::NONE),
        );
        self.check_pass_claim();
        self.note_lost(claimed.lost.len());
        self.run_loads(claimed.loads, super::rect_bottom(rect))
    }

    /// A clear of `rect` of the surface `holder` reads, every word to `word` in `planes`.
    /// Tiles wholly inside are only noted as filled; returns whether tiles are left that the
    /// rectangle covers in part: those are claimed here for the caller to clear on the image
    pub(super) fn clear_edram(
        &mut self,
        holder: Holder,
        surface: Surface,
        rect: vk::Rect2D,
        planes: Planes,
        word: u32,
    ) -> Result<bool, String> {
        let rect = rect_within_edram(&surface, rect);
        // A clear of whole rows of tiles (most are of a whole surface): a span filled, with
        // no list of tiles
        if surface.covers_whole_tiles(rect) {
            if let Some(span) = surface.whole_span(rect) {
                if self.edram.fill_span(span, planes, word).is_empty() {
                    self.check_pass_claim();
                    self.edram_counts.clears_as_fills += 1;
                    return Ok(false);
                }
            }
        }
        // (Tiles filled above are filled again to the same state)
        let whole = surface.whole_tiles(rect);
        let refused = self.edram.fill(whole.iter().copied(), planes, word);
        let mut is_whole = [false; frey_gpu::edram::TILES as usize];
        for &tile in &whole {
            is_whole[tile as usize] = true;
        }
        for &tile in &refused {
            is_whole[tile as usize] = false;
        }
        let partial: Vec<u32> = surface
            .rect_tiles(rect)
            .into_iter()
            .filter(|&tile| !is_whole[tile as usize])
            .collect();
        self.check_pass_claim();
        if partial.is_empty() {
            self.edram_counts.clears_as_fills += 1;
            return Ok(false);
        }
        self.edram_counts.clears_on_image += 1;
        // The image the caller clears, made if it is new
        let rows = rect.y.saturating_add(rect.height).min(super::TARGET_HEIGHT);
        match holder {
            Holder::Colour(key) => {
                self.target_rows(key, rows)?;
            }
            Holder::Depth(key) => self.depth_rows(key, rows)?,
        }
        let access = match holder {
            Holder::Colour(_) => Access::word(true),
            Holder::Depth(_) => Access::planes(planes, planes),
        };
        let claimed = self.edram.claim(holder, partial, access, &[], Planes::NONE);
        self.note_lost(claimed.lost.len());
        self.run_loads(claimed.loads, rect.y.saturating_add(rect.height))?;
        Ok(true)
    }

    fn note_lost(&mut self, lost: usize) {
        if lost != 0 {
            self.edram_counts.lost += lost as u64;
            self.ignored_note("EDRAM tiles lost: more images held them than are tracked");
        }
    }

    /// Brings what claims asked for into their images. Fills wait as clears for the image's
    /// next pass; loads from another image are drawn now, each in a pass of its own. The claim
    /// reaches down to row `reach`: rows past the end of EDRAM are brought no further
    fn run_loads(&mut self, loads: Vec<Load<Holder>>, reach: u32) -> Result<(), String> {
        if loads.is_empty() {
            return Ok(());
        }
        self.edram_counts.claims += 1;
        let log = super::debug().log_edram == Some(self.frames);
        for load in loads {
            let to = self.edram_reading(load.to);
            let height = match load.to {
                Holder::Colour(key) => self.targets.get(&key).map(|t| t.image.height),
                Holder::Depth(key) => self.depth_targets.get(&key).map(|t| t.image.height),
            };
            let Some(height) = height else {
                return Err(format!("EDRAM load into no image: {:?}", load.to));
            };
            let reach = height.min(reach);
            // Another surface's place: nothing is loaded, and no rectangles are needed
            let carried = load.image.is_none_or(|from| {
                carries(&to, &self.edram_reading(from))
                    || env_once!("FREY_EDRAM_ALL_LOADS").is_some()
            });
            if !carried && !log {
                self.edram_counts.not_carried += 1;
                self.edram_counts.not_carried_pixels += load.tiles.len() as u64
                    * u64::from(to.surface.pixels_per_tile() * to.surface.rows_per_tile());
                continue;
            }
            let rects: Vec<vk::Rect2D> = to
                .surface
                .tile_rects(&load.tiles, height)
                .into_iter()
                .map(vk_rect)
                .collect();
            if rects.is_empty() {
                continue;
            }
            if log {
                eprintln!(
                    "edram load: draw {} to {:?} from {:?} planes {} image planes {} fill {:08X} tiles {} rects {:?}",
                    self.draws,
                    load.to,
                    load.image,
                    load.planes.bits(),
                    load.image_planes.bits(),
                    load.fill,
                    load.tiles.len(),
                    rects
                        .iter()
                        .map(|r| (r.offset.x, r.offset.y, r.extent.width, r.extent.height))
                        .collect::<Vec<_>>(),
                );
            }
            match load.image {
                None => {
                    // Rows past the end of EDRAM follow the last row of tiles
                    // (`with_rows_past_edram`)
                    let rects: Vec<vk::Rect2D> = rects
                        .iter()
                        .map(|&rect| {
                            with_rows_past_edram(&to.surface, &to.surface, rect, reach, reach)
                        })
                        .collect();
                    self.load_fill(&load, &to, &rects)
                }
                Some(from) => {
                    // Debugging (env FREY_EDRAM_ALL_LOADS): every load done, bit for bit
                    let source = self.edram_reading(from);
                    if carries(&to, &source) {
                        let from_height = match from {
                            Holder::Colour(key) => self.targets.get(&key).map(|t| t.image.height),
                            Holder::Depth(key) => {
                                self.depth_targets.get(&key).map(|t| t.image.height)
                            }
                        }
                        .unwrap_or(0);
                        let rects: Vec<vk::Rect2D> = rects
                            .iter()
                            .map(|&rect| {
                                with_rows_past_edram(
                                    &to.surface,
                                    &source.surface,
                                    rect,
                                    reach,
                                    from_height,
                                )
                            })
                            .collect();
                        self.load_image(&load, from, &to, &rects)?;
                    } else if env_once!("FREY_EDRAM_ALL_LOADS").is_some() {
                        self.load_image(&load, from, &to, &rects)?;
                    } else {
                        if log {
                            eprintln!("edram load: the one above not carried");
                        }
                        self.edram_counts.not_carried += 1;
                        self.edram_counts.not_carried_pixels += pixels(&rects);
                    }
                }
            }
        }
        Ok(())
    }

    /// Tiles whose words are a constant: a clear of the image's rectangles, inside its next
    /// pass
    fn load_fill(&mut self, load: &Load<Holder>, to: &Reading, rects: &[vk::Rect2D]) {
        self.edram_counts.fills += load.tiles.len() as u64;
        self.edram_counts.fill_pixels += pixels(rects);
        match load.to {
            Holder::Colour(key) => {
                let color = fill_colour_value(to.format, load.fill);
                for &rect in rects {
                    // The image's own clear to the same value may wait already (`clear_rect`)
                    let waits = self.pending_clears.last().is_some_and(|clear| {
                        clear.key == key && clear.color == color && clear.covers(rect)
                    });
                    if !waits {
                        self.pending_clears.push(PendingClear { key, rect, color });
                    }
                }
            }
            Holder::Depth(key) => {
                let (depth, stencil) = fill_depth_value(to.format != 0, load.fill);
                for &rect in rects {
                    self.pending_depth_clears.push(PendingDepthClear {
                        key,
                        rect,
                        depth,
                        stencil,
                        aspects: depth_aspects(load.planes),
                    });
                }
            }
        }
    }

    /// The source image of a load made ready to be sampled, with its set
    fn load_source(&mut self, load: &Load<Holder>, from: Holder) -> Result<Source, String> {
        let reading = self.edram_reading(from);
        let transfer = self.edram_transfer;
        let set = match from {
            Holder::Colour(key) => {
                let rows = self.targets[&key].image.height;
                self.transition_rows(key, rows, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
                let view = self.targets[&key].image.view;
                self.slot.descriptors.image_set(
                    self.context.vk(),
                    &mut self.slot_pools_added,
                    ImageBindings::EdramColour(view),
                    |device, pool| transfer.colour_set(device, pool, view),
                )?
            }
            Holder::Depth(key) => {
                self.flush_depth_clears(Some(key))?;
                self.depth_layout(key, vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
                let [depth, stencil] = self.depth_views(key)?;
                self.slot.descriptors.image_set(
                    self.context.vk(),
                    &mut self.slot_pools_added,
                    ImageBindings::EdramDepth { depth, stencil },
                    |device, pool| transfer.depth_set(device, pool, depth, stencil),
                )?
            }
        };
        Ok(Source {
            reading,
            set,
            image_planes: load.image_planes,
            fill: load.fill,
        })
    }

    /// Tiles another image holds: drawn from it into `load.to`'s image
    fn load_image(
        &mut self,
        load: &Load<Holder>,
        from: Holder,
        to: &Reading,
        rects: &[vk::Rect2D],
    ) -> Result<(), String> {
        // A fill waits as a clear and leaves the open pass alone; a draw from another image
        // is a pass of its own
        self.end_pass(PassEnd::EdramLoad);
        let source = self.load_source(load, from)?;
        let transfer = self.edram_transfer;
        let (to, rects) = (*to, rects.to_vec());
        let bottom = rects
            .iter()
            .map(|r| r.offset.y as u32 + r.extent.height)
            .max()
            .unwrap_or(0);
        self.edram_counts.loads += 1;
        self.edram_counts.load_pixels += pixels(&rects);
        self.passes_begun[1] += 1;
        match load.to {
            Holder::Colour(key) => {
                // Clears asked for before come before the load
                self.flush_clears(Some(key))?;
                self.transition_rows(key, bottom, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
                let target = self.targets.get_mut(&key).expect("made");
                let (view, format) = (target.image.view, target.image.format);
                if !COLOUR_FORMATS.contains(&format) {
                    self.ignored_note(&format!("EDRAM load into a {format:?} image skipped"));
                    return Ok(());
                }
                target.drawn_height = target.drawn_height.max(bottom);
                let dependency = target.rendering_access(true);
                self.rec.commands(move |device, command| {
                    attachment_sync::record(device, command, &[dependency]);
                    // The format was checked above
                    let _ =
                        transfer.load_colour(device, command, view, format, &to, &source, &rects);
                });
            }
            Holder::Depth(key) => {
                self.flush_depth_clears(Some(key))?;
                let view = self.depth_layout_rows(key, bottom, DEPTH_LAYOUT)?;
                let target = self.depth_targets.get_mut(&key).expect("made");
                let dependency = target.rendering_access(true);
                let planes = load.planes;
                if planes.contains(Planes::LOW8) {
                    self.edram_counts.stencil_loads += 1;
                    if !self.context.device.stencil_export {
                        self.edram_counts.stencil_bit_loads += 1;
                    }
                }
                self.rec.commands(move |device, command| {
                    attachment_sync::record(device, command, &[dependency]);
                    transfer.load_depth(
                        device,
                        command,
                        view,
                        DEPTH_LAYOUT,
                        &to,
                        &source,
                        planes,
                        &rects,
                    );
                });
            }
        }
        // Its own pipeline layout and set were bound: draws bind theirs again
        self.last_binding = None;
        self.last_textures = None;
        Ok(())
    }

    /// The report's EDRAM line: totals since the start
    pub(super) fn edram_report_line(&self) -> String {
        let c = &self.edram_counts;
        format!(
            "edram: claims with loads {} | fills {} tiles {} px | image loads {} {} px (stencil {} by bits {}) | not carried (another surface's place) {} {} px | clears as fills {} on image {} | clear draws as fills {} | lost {} untracked {}",
            c.claims,
            c.fills,
            c.fill_pixels,
            c.loads,
            c.load_pixels,
            c.stencil_loads,
            c.stencil_bit_loads,
            c.not_carried,
            c.not_carried_pixels,
            c.clears_as_fills,
            c.clears_on_image,
            c.clear_draws,
            c.lost,
            c.untracked,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const Z_ALWAYS_WRITE: u32 = DEPTH_ENABLE | DEPTH_WRITE;

    #[test]
    fn depth_planes_follow_the_tests_and_masks() {
        assert_eq!(depth_planes(0, 0, 0), (Planes::NONE, Planes::NONE));
        assert_eq!(
            depth_planes(DEPTH_ENABLE, 0, 0),
            (Planes::HIGH24, Planes::NONE)
        );
        assert_eq!(
            depth_planes(Z_ALWAYS_WRITE, 0, 0),
            (Planes::HIGH24, Planes::HIGH24)
        );
        // Stencil with every operation KEEP only reads
        assert_eq!(
            depth_planes(STENCIL_ENABLE, 0xFF << STENCIL_WRITE_MASK_SHIFT, 0),
            (Planes::LOW8, Planes::NONE)
        );
        // A pass operation of REPLACE (field 2 at bits 14-16) writes while the mask lets it
        let replace = STENCIL_ENABLE | (2 << 14);
        assert_eq!(
            depth_planes(replace, 0xFF << STENCIL_WRITE_MASK_SHIFT, 0),
            (Planes::LOW8, Planes::LOW8)
        );
        assert_eq!(depth_planes(replace, 0, 0), (Planes::LOW8, Planes::NONE));
    }

    fn colour(base: u32, pitch: u32, msaa: u32, format: u32) -> Reading {
        let key = TargetKey {
            base,
            format,
            pitch,
            samples: 1,
            msaa,
        };
        Reading {
            surface: colour_surface(key, format),
            format,
        }
    }

    fn depth(base: u32, pitch: u32, msaa: u32) -> Reading {
        Reading {
            surface: depth_surface((base, pitch, 1, msaa)),
            format: 0,
        }
    }

    /// Fable II clears its 2x 1120-wide scene depth through a 4x surface 560 wide: 14 tiles
    /// across both ways. 14 does not divide the 2048 tiles of EDRAM: a place compared modulo
    /// that took the two for surfaces laid out apart, the clear never reached the scene's
    /// depth and its top band kept the frame before
    #[test]
    fn regrouped_samples_carry_over_at_any_width() {
        assert!(carries(&depth(1008, 1120, 1), &depth(1008, 560, 2)));
        assert!(carries(&depth(1008, 1120, 0), &depth(1008, 560, 2)));
        assert!(carries(&colour(0, 1120, 1, 3), &colour(0, 1120, 0, 3)));
        // Rows of the same surface seen from a lower start
        assert!(carries(&depth(630, 1120, 0), &depth(0, 1120, 0)));
        assert!(carries(&depth(0, 1120, 0), &depth(630, 1120, 0)));
        assert!(!carries(&depth(631, 1120, 0), &depth(0, 1120, 0)));
    }

    /// Fable II's scene depth: 1120 wide 2x at tile 1008 has 592 rows in EDRAM and is drawn
    /// 720 rows tall. Its clear comes through a 4x surface at the same tiles; the rows past
    /// the end kept the depth of the frame before and the picture's last rows went wrong
    #[test]
    fn a_load_reaching_the_end_of_edram_takes_the_rows_past_it() {
        let to = depth(1008, 1120, 1).surface;
        let from = depth(1008, 560, 2).surface;
        let rect = |y: u32, height: u32| vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: y as i32 },
            extent: vk::Extent2D {
                width: 1120,
                height,
            },
        };
        assert_eq!(rows_within_edram(&to, u32::MAX), 592);
        let whole = with_rows_past_edram(&to, &from, rect(0, 592), 720, 720);
        assert_eq!(whole.extent.height, 720);
        // No further than the source image goes
        let short = with_rows_past_edram(&to, &from, rect(0, 592), 720, 640);
        assert_eq!(short.extent.height, 640);
        // A load that stops above the end is left as it is
        let above = with_rows_past_edram(&to, &from, rect(0, 576), 720, 720);
        assert_eq!(above.extent.height, 576);
        // The source starts 27 rows of tiles above: its 720 rows end at row 288 of `to`
        let lower = depth(630, 1120, 0).surface;
        let from_lower = with_rows_past_edram(&to, &lower, rect(0, 592), 720, 720);
        assert_eq!(from_lower.extent.height, 592);
    }

    /// Fable II clears depth and stencil with rectangles, often through another reading of the
    /// tiles than the one drawn next. Drawn, each cost a pass and then a load from image to
    /// image; noted as a fill it costs a clear of whichever image uses the tiles
    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn a_clear_drawn_as_a_rectangle_is_a_fill_and_no_draw() {
        use crate::renderer::coverage_tests::{rectangle_bus, rectangle_draw};
        use frey_gpu::renderer::Renderer;
        const WIDTH: u32 = 160;
        const HEIGHT: u32 = 16;
        const DEPTH_ONLY: u32 = 5;
        // Both tests always, depth written, stencil replaced
        const CLEAR_CONTROL: u32 = 0x8777;
        const REFERENCE: u32 = 0x12;
        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut bus = rectangle_bus(WIDTH, HEIGHT);
        for (register, value) in [
            (reg::RB_MODECONTROL, DEPTH_ONLY),
            (reg::RB_DEPTHCONTROL, CLEAR_CONTROL),
            (reg::RB_STENCILREFMASK, 0x00FF_0000 | REFERENCE),
            (reg::PA_CL_CLIP_CNTL, crate::renderer::CLIP_DISABLE),
        ] {
            bus.registers.set(register, value);
        }
        renderer.draw(&mut bus, &rectangle_draw(&[])).unwrap();
        assert_eq!(renderer.edram_counts.clear_draws, 1);
        assert!(renderer.pass.is_none());
        // The pass-through shader's z is one
        let word = 0xFFFF_FF00 | REFERENCE;
        assert_eq!(renderer.edram.filled(0), Some(word));
        assert_eq!(renderer.edram.filled(1), Some(word));
        // Half a tile: drawn
        bus.registers
            .set(reg::PA_SC_WINDOW_SCISSOR_BR, WIDTH / 4 | (HEIGHT << 16));
        renderer.draw(&mut bus, &rectangle_draw(&[])).unwrap();
        assert_eq!(renderer.edram_counts.clear_draws, 1);
        assert!(renderer.pass.is_some());
        renderer.finish().unwrap();
    }

    #[test]
    fn another_surface_at_the_place_does_not_carry_over() {
        // Another width: the tiles lie in other rows
        assert!(!carries(&colour(0, 1280, 0, 3), &colour(0, 560, 0, 3)));
        assert!(!carries(&depth(0, 1040, 0), &depth(0, 1280, 0)));
        // Another colour format at the same place: the same words
        assert!(carries(&colour(0, 560, 0, 0), &colour(0, 560, 0, 3)));
        assert!(carries(&colour(0, 320, 0, 14), &colour(0, 320, 0, 3)));
        // 64-bit samples against 32-bit ones
        assert!(!carries(&colour(0, 640, 0, 7), &colour(0, 1280, 0, 0)));
        // The same bits under two names
        assert!(carries(&colour(0, 560, 0, 10), &colour(0, 560, 0, 2)));
        // Depth and 8:8:8:8 are cleared through each other
        assert!(carries(&colour(0, 1120, 0, 0), &depth(0, 1120, 0)));
        assert!(carries(&depth(0, 1120, 0), &colour(0, 560, 2, 0)));
        assert!(!carries(&colour(0, 1120, 0, 3), &depth(0, 1120, 0)));
    }

    #[test]
    fn red_of_8888_is_the_stencil_plane() {
        assert_eq!(written_planes(0, 0b0001), Planes::LOW8);
        assert_eq!(written_planes(1, 0b1110), Planes::HIGH24);
        assert_eq!(written_planes(0, 0b1111), Planes::WORD);
        assert_eq!(written_planes(0, 0), Planes::NONE);
        // Other formats keep their channels across the byte boundary
        assert_eq!(written_planes(3, 0b0001), Planes::WORD);
    }

    #[test]
    fn a_pass_claim_covers_what_it_holds() {
        let pass = PassClaim {
            written: Planes::LOW8.bits(),
            depth: Planes::WORD,
            depth_written: Planes::HIGH24,
            rows: 720,
        };
        let need = PassClaim {
            written: Planes::LOW8.bits(),
            depth: Planes::HIGH24,
            depth_written: Planes::NONE,
            rows: 576,
        };
        assert!(pass.covers(&need));
        assert!(!pass.covers(&PassClaim { rows: 721, ..need }));
        assert!(!pass.covers(&PassClaim {
            written: Planes::WORD.bits(),
            ..need
        }));
        assert!(!pass.covers(&PassClaim {
            depth_written: Planes::LOW8,
            depth: Planes::LOW8,
            ..need
        }));
    }
}
