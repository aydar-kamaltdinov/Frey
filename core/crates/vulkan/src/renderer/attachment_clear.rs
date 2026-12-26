// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Deferred EDRAM clears. A resolve's clear can join the next draw pass on its
//! attachment or run in its own rendering instance before another operation uses it.

use ash::vk;
use frey_gpu::bus::GpuBus;
use frey_gpu::edram::tiles::Planes;

use super::{
    attachment_sync, clear_color_for_format, debug, edram_claims, rect_bottom, reg, DepthKey,
    PassEnd, Target, TargetKey, VulkanRenderer, DEPTH_FLOAT, DEPTH_LAYOUT, DEPTH_STENCIL,
    MAX_TARGETS,
};

fn clear_rect_area(rect: vk::Rect2D) -> vk::ClearRect {
    vk::ClearRect {
        rect,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn rect_inside(rect: vk::Rect2D, area: (u32, u32)) -> bool {
    rect.offset.x as u32 + rect.extent.width <= area.0
        && rect.offset.y as u32 + rect.extent.height <= area.1
}

fn rect_below(rect: vk::Rect2D, height: u32) -> bool {
    i64::from(rect.offset.y) >= i64::from(height)
}

fn rect_covers(rect: vk::Rect2D, area: vk::Rect2D) -> bool {
    rect.offset.x <= area.offset.x
        && rect.offset.y <= area.offset.y
        && rect.offset.x as i64 + rect.extent.width as i64
            >= area.offset.x as i64 + area.extent.width as i64
        && rect.offset.y as i64 + rect.extent.height as i64
            >= area.offset.y as i64 + area.extent.height as i64
}

/// Consume one attachment's clears in order. A full clear replaces only this
/// attachment's earlier rectangles. Depth and stencil share a single load op.
pub(super) fn take_load_clear<T>(
    pending: &mut Vec<T>,
    area: vk::Rect2D,
    rectangles: &mut Vec<(vk::ClearAttachment, vk::ClearRect)>,
    select: impl Fn(&T) -> Option<(vk::Rect2D, vk::ClearAttachment)>,
) -> Option<vk::ClearValue> {
    let first = rectangles.len();
    let mut load = None;
    pending.retain(|clear| {
        let Some((rect, attachment)) = select(clear) else {
            return true;
        };
        if !rect_inside(rect, (area.extent.width, area.extent.height)) {
            return true;
        }
        let aspects = attachment.aspect_mask;
        if (aspects == vk::ImageAspectFlags::COLOR || aspects == DEPTH_STENCIL)
            && rect_covers(rect, area)
        {
            rectangles.truncate(first);
            load = Some(attachment.clear_value);
        } else {
            rectangles.push((attachment, clear_rect_area(rect)));
        }
        false
    });
    load
}

fn rect_covers_image(rect: vk::Rect2D, width: u32, height: u32) -> bool {
    rect.offset.x == 0
        && rect.offset.y == 0
        && rect.extent.width >= width
        && rect.extent.height >= height
}

/// Cuts clears matching `matches` at the bottom of a pass of `area` (width, height): the part
/// below waits for a taller pass. Returns false when a clear does not fit the pass's width.
fn partition_clears<T: Copy>(
    clears: &mut Vec<T>,
    area: (u32, u32),
    matches: impl Fn(&T) -> bool,
    rect_mut: impl Fn(&mut T) -> &mut vk::Rect2D,
) -> bool {
    let (width, height) = area;
    let mut i = 0;
    while i < clears.len() {
        let mut clear = clears[i];
        i += 1;
        let rect = *rect_mut(&mut clear);
        if !matches(&clear) || rect_below(rect, height) {
            continue;
        }
        if rect.offset.x < 0
            || rect.offset.y < 0
            || i64::from(rect.offset.x) + i64::from(rect.extent.width) > i64::from(width)
        {
            return false;
        }
        let upper = height - rect.offset.y as u32;
        if rect.extent.height > upper {
            rect_mut(&mut clears[i - 1]).extent.height = upper;
            let lower_rect = rect_mut(&mut clear);
            lower_rect.offset.y = height as i32;
            lower_rect.extent.height -= upper;
            clears.insert(i, clear);
            i += 1;
        }
    }
    true
}

/// A colour clear of a resolve not recorded yet (`VulkanRenderer::pending_clears`)
#[derive(Clone, Copy)]
pub(super) struct PendingClear {
    pub(super) key: TargetKey,
    pub(super) rect: vk::Rect2D,
    pub(super) color: [f32; 4],
}

impl PendingClear {
    /// The clear of `color_attachment`, bound through its sRGB view when `gamma`: the view
    /// encodes the value, so that the image holds `color` either way
    pub(super) fn attachment(&self, color_attachment: u32, gamma: bool) -> vk::ClearAttachment {
        let mut color = self.color;
        if gamma {
            let [rgb @ .., _alpha] = &mut color;
            for channel in rgb {
                *channel = crate::texture_sign::srgb_to_linear(*channel);
            }
        }
        vk::ClearAttachment {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            color_attachment,
            clear_value: vk::ClearValue {
                color: vk::ClearColorValue { float32: color },
            },
        }
    }

    pub(super) fn area(&self) -> vk::ClearRect {
        clear_rect_area(self.rect)
    }

    /// Whether the rectangle lies within a pass of `area` (width, height)
    pub(super) fn inside(&self, area: (u32, u32)) -> bool {
        rect_inside(self.rect, area)
    }

    /// A band below the render area cannot affect any pixel of this pass.
    pub(super) fn below(&self, height: u32) -> bool {
        rect_below(self.rect, height)
    }

    pub(super) fn covers(&self, area: vk::Rect2D) -> bool {
        rect_covers(self.rect, area)
    }

    /// The lowest row a later whole clear still has to cover.
    fn recorded_on(&self, target: &mut Target) {
        let bottom = self.rect.offset.y as u32 + self.rect.extent.height;
        if self.color.iter().any(|channel| channel.to_bits() != 0) {
            target.drawn_height = target.drawn_height.max(bottom);
        } else if self.rect.offset == vk::Offset2D::default()
            && self.rect.extent.width >= target.image.width
            && bottom >= target.drawn_height
        {
            target.drawn_height = 0;
            target.has_float10 = false;
        }
    }
}

fn partition_for_pass(clears: &mut Vec<PendingClear>, key: TargetKey, area: (u32, u32)) -> bool {
    partition_clears(clears, area, |c| c.key == key, |c| &mut c.rect)
}

/// A depth and stencil clear of a resolve not recorded yet
/// (`VulkanRenderer::pending_depth_clears`), on the depth target `key` (base, pitch)
#[derive(Clone, Copy)]
pub(super) struct PendingDepthClear {
    pub(super) key: DepthKey,
    pub(super) rect: vk::Rect2D,
    pub(super) depth: f32,
    pub(super) stencil: u32,
    /// Depth, stencil or both
    pub(super) aspects: vk::ImageAspectFlags,
}

impl PendingDepthClear {
    pub(super) fn attachment(&self) -> vk::ClearAttachment {
        vk::ClearAttachment {
            aspect_mask: self.aspects,
            color_attachment: 0,
            clear_value: vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: self.depth,
                    stencil: self.stencil,
                },
            },
        }
    }

    pub(super) fn area(&self) -> vk::ClearRect {
        clear_rect_area(self.rect)
    }

    /// Whether the rectangle lies within a pass of `area` (width, height)
    pub(super) fn inside(&self, area: (u32, u32)) -> bool {
        rect_inside(self.rect, area)
    }

    /// A band below the render area cannot affect any pixel of this pass
    pub(super) fn below(&self, height: u32) -> bool {
        rect_below(self.rect, height)
    }
}

/// Whether a clear of depth target `key` waits that reaches rows above `height`
pub(super) fn depth_clear_in_pass(
    clears: &[PendingDepthClear],
    key: DepthKey,
    height: u32,
) -> bool {
    clears
        .iter()
        .any(|clear| clear.key == key && !clear.below(height))
}

/// Cuts the depth clears of `key` at the bottom of a pass of `area` (width, height): the part
/// below waits for a taller pass. False when one does not fit the pass's width
pub(super) fn partition_depth_for_pass(
    clears: &mut Vec<PendingDepthClear>,
    key: DepthKey,
    area: (u32, u32),
) -> bool {
    partition_clears(clears, area, |c| c.key == key, |c| &mut c.rect)
}

pub(super) fn color_clear_in_pass(
    clears: &[PendingClear],
    colors: &[Option<TargetKey>; MAX_TARGETS],
    height: u32,
) -> bool {
    clears
        .iter()
        .any(|clear| !clear.below(height) && colors.contains(&Some(clear.key)))
}

/// Clears the normal preparation of an already-open pass may settle. Deferred work for
/// other images remains queued until one of those images is used, and the part of a clear
/// below the pass until a taller pass.
pub(super) fn has_pending_attachment_clear(
    colors: &[Option<TargetKey>; MAX_TARGETS],
    depth: DepthKey,
    pass_height: u32,
    color_clears: &[PendingClear],
    depth_clears: &[PendingDepthClear],
) -> bool {
    color_clear_in_pass(color_clears, colors, pass_height)
        || depth_clear_in_pass(depth_clears, depth, pass_height)
}

impl VulkanRenderer {
    /// A resolve's clears over `rect` of colour target `target_key` and of the depth target
    /// at RB_DEPTH_INFO's base as wide (`clear_color`, `clear_depth`; RB_COLOR_CLEAR,
    /// reg::RB_DEPTH_CLEAR)
    pub(super) fn clear_rect(
        &mut self,
        bus: &mut dyn GpuBus,
        target_key: TargetKey,
        rect: vk::Rect2D,
        clear_color: bool,
        clear_depth: bool,
    ) -> Result<(), String> {
        if rect.extent.width == 0 || rect.extent.height == 0 {
            return Ok(());
        }
        if clear_depth {
            // D24S8 clear value: depth in the top 24 bits
            let value = bus.registers().get(reg::RB_DEPTH_CLEAR);
            let floating = bus.registers().get(reg::RB_DEPTH_INFO) & DEPTH_FLOAT != 0;
            let depth = crate::depth_color::clear_depth(value, floating);
            if debug().log_resolves && self.log.len() < 4000 {
                let base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
                self.log.push(format!(
                    "  depth clear {depth} ({value:08X}) of ({base:03X}, {}) rect {:?}",
                    target_key.pitch, rect
                ));
            }
            let base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
            let samples = target_key.samples.max(1);
            let key = (base, target_key.pitch, samples, target_key.msaa);
            // Whole tiles are noted as cleared for whichever image uses them next. The image
            // named here, when there is one, is cleared as well: another surface may take the
            // tiles in between, whose bits never come back to this one (`carries`), and the
            // clear must not be lost with them
            let on_image = samples > 1
                || self.clear_edram(
                    edram_claims::Holder::Depth(key),
                    edram_claims::depth_surface(key),
                    rect,
                    Planes::WORD,
                    value,
                )?
                || self.depth_targets.contains_key(&key);
            if on_image {
                // The target made if it is new; the clear waits for the next pass on it
                if !self.depth_targets.contains_key(&key) {
                    self.depth_layout_rows(key, rect_bottom(rect), DEPTH_LAYOUT)?;
                }
                if let Some(target) = self.depth_targets.get_mut(&key) {
                    target.float_depth = floating;
                }
                self.pending_depth_clears.push(PendingDepthClear {
                    key,
                    rect,
                    depth,
                    stencil: value & 0xFF,
                    aspects: DEPTH_STENCIL,
                });
            }
        }
        if clear_color {
            let value = bus.registers().get(reg::RB_COLOR_CLEAR);
            let source = (bus.registers().get(reg::RB_COPY_CONTROL) & 3) as usize;
            let raw_format = (bus.registers().get(reg::COLOR_INFO_REGISTERS[source]) >> 16) & 0xF;
            let color = clear_color_for_format(raw_format, value);
            if debug().log_resolves && self.log.len() < 4000 {
                self.log.push(format!(
                    "  color clear fmt {raw_format} ({value:08X}) -> {color:?} of ({:03X}, {}) rect {rect:?}",
                    target_key.base, target_key.pitch
                ));
            }
            // A 64-bit sample's two words differ in general: its tiles are not one word
            let on_image = target_key.samples > 1
                || crate::xenos_formats::is_64bit_color_format(raw_format)
                || self.clear_edram(
                    edram_claims::Holder::Colour(target_key),
                    self.colour_surface_of(target_key),
                    rect,
                    Planes::WORD,
                    value,
                )?
                || self.targets.contains_key(&target_key);
            if on_image {
                if crate::xenos_formats::is_64bit_color_format(raw_format) {
                    self.claim_colour_write(target_key, rect)?;
                }
                // Most resolves go on drawing to the target: the clear waits for that pass
                self.target_rows(target_key, rect_bottom(rect))?;
                self.pending_clears.push(PendingClear {
                    key: target_key,
                    rect,
                    color,
                });
            }
        }
        Ok(())
    }

    /// Records a standalone dynamic rendering pass to execute a single color or depth clear.
    #[allow(clippy::too_many_arguments)]
    fn record_standalone_clear(
        &mut self,
        view: vk::ImageView,
        layout: vk::ImageLayout,
        is_depth: bool,
        whole: bool,
        dependency: Option<attachment_sync::Dependency>,
        rect: vk::Rect2D,
        attachment: vk::ClearAttachment,
        area: vk::ClearRect,
    ) {
        self.rec.commands(move |device, command| {
            attachment_sync::record(device, command, &[dependency]);
            let info = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(layout)
                .load_op(if whole {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                })
                .clear_value(attachment.clear_value)
                .store_op(vk::AttachmentStoreOp::STORE);
            let color_attachments = [info];
            let rendering = vk::RenderingInfo::default()
                .render_area(rect)
                .layer_count(1);
            let rendering = if is_depth {
                rendering.depth_attachment(&info).stencil_attachment(&info)
            } else {
                rendering.color_attachments(&color_attachments)
            };
            // SAFETY: a rendering pass of its own around the clear, the image in that layout
            unsafe {
                device.cmd_begin_rendering(command, &rendering);
                if !whole {
                    device.cmd_clear_attachments(command, &[attachment], &[area]);
                }
                device.cmd_end_rendering(command);
            }
        });
    }

    /// A pending clear in a rendering pass of its own
    pub(super) fn clear_color_now(&mut self, clear: PendingClear) -> Result<(), String> {
        self.end_pass(PassEnd::ClearColor);
        self.transition_rows(
            clear.key,
            rect_bottom(clear.rect),
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        )?;
        let target = self.targets.get_mut(&clear.key).expect("made");
        clear.recorded_on(target);
        let view = target.image.view;
        // The whole image: cleared as the pass begins, nothing loaded only to be overwritten
        let whole = rect_covers_image(clear.rect, target.image.width, target.image.height);
        let dependency = target.rendering_access(!whole);
        self.clear_passes[1] += 1;
        self.record_standalone_clear(
            view,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            false,
            whole,
            dependency,
            clear.rect,
            clear.attachment(0, false),
            clear.area(),
        );
        Ok(())
    }

    /// A pending depth clear in a rendering pass of its own
    #[track_caller]
    pub(super) fn clear_depth_now(&mut self, clear: PendingDepthClear) -> Result<(), String> {
        self.end_pass(PassEnd::ClearDepth);
        let view = self.depth_layout_rows(clear.key, rect_bottom(clear.rect), DEPTH_LAYOUT)?;
        let target = self.depth_targets.get_mut(&clear.key).expect("made");
        let whole = clear.aspects == DEPTH_STENCIL
            && rect_covers_image(clear.rect, target.image.width, target.image.height);
        let dependency = target.rendering_access(!whole);
        self.clear_passes[0] += 1;
        if debug().log_edram == Some(self.frames) {
            eprintln!(
                "edram depth clear pass: draw {} {:?} rect {:?} aspects {:?} from {}",
                self.draws,
                clear.key,
                (
                    clear.rect.offset.x,
                    clear.rect.offset.y,
                    clear.rect.extent.width,
                    clear.rect.extent.height
                ),
                clear.aspects,
                std::panic::Location::caller(),
            );
        }
        self.record_standalone_clear(
            view,
            DEPTH_LAYOUT,
            true,
            whole,
            dependency,
            clear.rect,
            clear.attachment(),
            clear.area(),
        );
        Ok(())
    }

    /// Clears now what is pending for depth target `key` (all: None), in the order asked for
    #[track_caller]
    pub(super) fn flush_depth_clears(&mut self, key: Option<DepthKey>) -> Result<(), String> {
        let mut index = 0;
        while index < self.pending_depth_clears.len() {
            if key.is_some_and(|key| self.pending_depth_clears[index].key != key) {
                index += 1;
                continue;
            }
            let clear = self.pending_depth_clears.remove(index);
            self.clear_depth_now(clear)?;
        }
        Ok(())
    }

    /// Clears now what is pending for `key` (all targets: None), in the order asked for
    pub(super) fn flush_clears(&mut self, key: Option<TargetKey>) -> Result<(), String> {
        let mut index = 0;
        while index < self.pending_clears.len() {
            if key.is_some_and(|key| self.pending_clears[index].key != key) {
                index += 1;
                continue;
            }
            let clear = self.pending_clears.remove(index);
            self.clear_color_now(clear)?;
        }
        Ok(())
    }

    /// Clears waiting for the targets of the open pass, inside its `area` (width, height): done
    /// in the pass, which stays open. Ending it to clear as the next one begins has a tiling
    /// GPU store every attachment and load it again
    pub(super) fn clear_inside_open_pass(
        &mut self,
        bound: &[Option<TargetKey>; MAX_TARGETS],
        depth_key: DepthKey,
        area: (u32, u32),
    ) {
        let mut clears: Vec<(vk::ClearAttachment, vk::ClearRect)> = Vec::new();
        // The part of a clear below the pass waits for a taller one
        partition_depth_for_pass(&mut self.pending_depth_clears, depth_key, area);
        for (attachment, target) in bound.iter().flatten().enumerate() {
            partition_for_pass(&mut self.pending_clears, *target, area);
            let mut index = 0;
            while index < self.pending_clears.len() {
                let clear = &self.pending_clears[index];
                if clear.key != *target || !clear.inside(area) {
                    index += 1;
                    continue;
                }
                let clear = self.pending_clears.remove(index);
                if let Some(image) = self.targets.get_mut(target) {
                    clear.recorded_on(image);
                }
                self.pass_target_drawn[attachment] = None;
                clears.push((
                    clear.attachment(attachment as u32, self.pass_gamma.contains(attachment)),
                    clear.area(),
                ));
            }
        }
        self.pending_depth_clears.retain(|clear| {
            let mine = clear.key == depth_key && clear.inside(area);
            if mine {
                clears.push((clear.attachment(), clear.area()));
            }
            !mine
        });
        if clears.is_empty() {
            return;
        }
        self.clears_inside_open_pass += clears.len() as u64;
        self.rec.clear_in_pass(move |device, command| {
            for (attachment, rectangle) in clears {
                // SAFETY: inside the open pass, the rectangle within its area
                unsafe { device.cmd_clear_attachments(command, &[attachment], &[rectangle]) };
            }
        });
    }

    /// Before a draw pass on `bound`: clears that cannot go inside it happen now
    pub(super) fn settle_clears_for_pass(
        &mut self,
        bound: &[Option<TargetKey>; MAX_TARGETS],
        area: (u32, u32),
        pass_stays_open: bool,
    ) -> Result<(), String> {
        for target in bound.iter().flatten() {
            let needs_flush = if pass_stays_open && self.pass.is_some() {
                self.pending_clears
                    .iter()
                    .any(|clear| clear.key == *target && !clear.below(self.pass_height))
            } else {
                !partition_for_pass(&mut self.pending_clears, *target, area)
            };
            if needs_flush {
                self.flush_clears(Some(*target))?;
            }
        }
        Ok(())
    }
}
