// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Deferred EDRAM clears. A resolve's clear can join the next draw pass on its
//! attachment or run in its own rendering instance before another operation uses it.

use ash::vk;
use frey_gpu::bus::GpuBus;

use super::{
    attachment_sync, clear_color_for_format, debug, reg, PassEnd, Target, TargetKey,
    VulkanRenderer, COLOR_INFO_REGISTERS, DEPTH_FLOAT, DEPTH_LAYOUT, DEPTH_STENCIL, MAX_TARGETS,
    RB_DEPTH_CLEAR,
};

/// A colour clear of a resolve not recorded yet (`VulkanRenderer::pending_clears`)
#[derive(Clone, Copy)]
pub(super) struct PendingClear {
    pub(super) key: TargetKey,
    pub(super) rect: vk::Rect2D,
    pub(super) color: [f32; 4],
}

impl PendingClear {
    pub(super) fn attachment(&self, color_attachment: u32) -> vk::ClearAttachment {
        vk::ClearAttachment {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            color_attachment,
            clear_value: vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: self.color,
                },
            },
        }
    }

    pub(super) fn area(&self) -> vk::ClearRect {
        vk::ClearRect {
            rect: self.rect,
            base_array_layer: 0,
            layer_count: 1,
        }
    }

    /// Whether the rectangle lies within a pass of `area` (width, height)
    pub(super) fn inside(&self, area: (u32, u32)) -> bool {
        let right = self.rect.offset.x as u32 + self.rect.extent.width;
        let bottom = self.rect.offset.y as u32 + self.rect.extent.height;
        right <= area.0 && bottom <= area.1
    }

    /// A band below the render area cannot affect any pixel of this pass.
    pub(super) fn below(&self, height: u32) -> bool {
        i64::from(self.rect.offset.y) >= i64::from(height)
    }

    pub(super) fn covers(&self, area: vk::Rect2D) -> bool {
        self.rect.offset.x <= area.offset.x
            && self.rect.offset.y <= area.offset.y
            && self.rect.offset.x as i64 + self.rect.extent.width as i64
                >= area.offset.x as i64 + area.extent.width as i64
            && self.rect.offset.y as i64 + self.rect.extent.height as i64
                >= area.offset.y as i64 + area.extent.height as i64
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

/// Partition colour clears at the next pass boundary without changing their order on any row.
fn partition_for_pass(clears: &mut Vec<PendingClear>, key: TargetKey, area: (u32, u32)) -> bool {
    let (width, height) = area;
    let mut i = 0;
    while i < clears.len() {
        let clear = clears[i];
        i += 1;
        if clear.key != key || clear.below(height) {
            continue;
        }
        let rect = clear.rect;
        if rect.offset.x < 0
            || rect.offset.y < 0
            || i64::from(rect.offset.x) + i64::from(rect.extent.width) > i64::from(width)
        {
            return false;
        }
        let upper = height - rect.offset.y as u32;
        if rect.extent.height > upper {
            let mut lower = clear;
            lower.rect.offset.y = height as i32;
            lower.rect.extent.height -= upper;
            clears[i - 1].rect.extent.height = upper;
            clears.insert(i, lower);
            i += 1;
        }
    }
    true
}

/// A depth and stencil clear of a resolve not recorded yet
/// (`VulkanRenderer::pending_depth_clears`), on the depth target `key` (base, pitch)
pub(super) struct PendingDepthClear {
    pub(super) key: (u32, u32, u32),
    pub(super) rect: vk::Rect2D,
    pub(super) depth: f32,
    pub(super) stencil: u32,
}

impl PendingDepthClear {
    pub(super) fn attachment(&self) -> vk::ClearAttachment {
        vk::ClearAttachment {
            aspect_mask: DEPTH_STENCIL,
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
        vk::ClearRect {
            rect: self.rect,
            base_array_layer: 0,
            layer_count: 1,
        }
    }

    /// Whether the rectangle lies within a pass of `area` (width, height)
    pub(super) fn inside(&self, area: (u32, u32)) -> bool {
        let right = self.rect.offset.x as u32 + self.rect.extent.width;
        let bottom = self.rect.offset.y as u32 + self.rect.extent.height;
        right <= area.0 && bottom <= area.1
    }

    pub(super) fn covers(&self, area: vk::Rect2D) -> bool {
        self.rect.offset.x <= area.offset.x
            && self.rect.offset.y <= area.offset.y
            && self.rect.offset.x as i64 + self.rect.extent.width as i64
                >= area.offset.x as i64 + area.extent.width as i64
            && self.rect.offset.y as i64 + self.rect.extent.height as i64
                >= area.offset.y as i64 + area.extent.height as i64
    }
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
/// other images remains queued until one of those images is used.
pub(super) fn has_pending_attachment_clear(
    colors: &[Option<TargetKey>; MAX_TARGETS],
    depth: (u32, u32, u32),
    pass_height: u32,
    color_clears: &[PendingClear],
    depth_clears: &[PendingDepthClear],
    depth_as_color: Option<(TargetKey, (u32, u32, u32))>,
) -> bool {
    color_clear_in_pass(color_clears, colors, pass_height)
        || depth_clears.iter().any(|clear| clear.key == depth)
        || depth_as_color
            .is_some_and(|(color, target)| colors.contains(&Some(color)) || target == depth)
}

impl VulkanRenderer {
    /// Clears the colour target to 0, whole, and the target without MSAA twice as wide at the
    /// same EDRAM place if there is one (a 4x MSAA surface covers the same memory: Beyond Good
    /// & Evil HD clears its 320×180 glow buffer as a 160-wide 4x surface)
    pub(super) fn clear_color_target(&mut self, bus: &mut dyn GpuBus) -> Result<(), String> {
        let key = self.color_target(bus)?;
        let wide = TargetKey {
            pitch: key.pitch * 2,
            samples: 1,
            ..key
        };
        self.clear_whole(key)?;
        if self.targets.contains_key(&wide) {
            self.clear_whole(wide)?;
        }
        Ok(())
    }

    pub(super) fn clear_whole(&mut self, key: TargetKey) -> Result<(), String> {
        if self
            .pending_depth_as_color
            .as_ref()
            .is_some_and(|pending| pending.key == key)
        {
            self.flush_depth_as_color()?;
        }
        // Any deferred clears of this image precede, and are covered by, this one.
        // An operation that consumed them would already have recorded them.
        self.pending_clears.retain(|clear| clear.key != key);
        // Nothing written since its creation or last clear: already all zero (a new target is
        // cleared when made, then the title's own clear came before any draw: two clears in a
        // row with no barrier between them). Not with FREY_NEW_IMAGE_VALUE (new images are
        // not zero then)
        if self
            .targets
            .get(&key)
            .is_some_and(|target| target.drawn_height == 0)
            && env_once!("FREY_NEW_IMAGE_VALUE").is_none()
        {
            self.whole_clears_skipped += 1;
            return Ok(());
        }
        // While a pass is open on other targets (the wide twin of a 4x MSAA surface at the same
        // EDRAM place: Fable II clears its 280- and 560-wide ones while drawing into the other):
        // pending like a resolve's clear, done before the target's next use (a pass on it
        // takes it inside, a layout change or the submission flushes it), not ending this pass
        if let (Some((bound, _)), Some(target)) = (self.pass, self.targets.get(&key)) {
            let (width, height, drawn_height) =
                (target.image.width, target.image.height, target.drawn_height);
            // An attachment of the open pass whose area covers every row ever drawn to it
            // (rows below `drawn_height` are still 0 from creation/clear): cleared inside it
            let area_width = bound
                .iter()
                .flatten()
                .map(|target| target.pitch)
                .min()
                .unwrap_or(0);
            let attachment = bound.iter().flatten().position(|attached| *attached == key);
            if let Some(attachment) = attachment {
                let clear_height = self.pass_height.min(height);
                if area_width >= width && clear_height >= drawn_height {
                    let clear = PendingClear {
                        key,
                        rect: vk::Rect2D {
                            offset: vk::Offset2D::default(),
                            extent: vk::Extent2D {
                                width,
                                height: clear_height,
                            },
                        },
                        color: [0.0; 4],
                    };
                    let (attachment, rectangle) =
                        (clear.attachment(attachment as u32), clear.area());
                    // SAFETY: inside the open pass, the rectangle within its area; an
                    // attachment clear leaves the bound graphics state as it is
                    self.rec.preserve_graphics(move |device, command| unsafe {
                        device.cmd_clear_attachments(command, &[attachment], &[rectangle])
                    });
                    if let Some(target) = self.targets.get_mut(&key) {
                        target.drawn_height = 0;
                        target.has_float10 = false;
                    }
                    self.whole_clears_in_pass += 1;
                    return Ok(());
                }
            } else {
                self.pending_clears.push(PendingClear {
                    key,
                    rect: vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent: vk::Extent2D { width, height },
                    },
                    color: [0.0; 4],
                });
                self.whole_clears_deferred += 1;
                return Ok(());
            }
        }
        if key.samples > 1 {
            let (width, height) = {
                let target = self.target(key)?;
                (target.image.width, target.image.height)
            };
            return self.clear_color_now(PendingClear {
                key,
                rect: vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: vk::Extent2D { width, height },
                },
                color: [0.0; 4],
            });
        }
        self.end_pass(PassEnd::ClearWhole);
        self.transition(key, vk::ImageLayout::TRANSFER_DST_OPTIMAL)?;
        let image = self.targets[&key].image.image;
        if let Some(target) = self.targets.get_mut(&key) {
            target.drawn_height = 0;
            target.has_float10 = false;
        }
        // SAFETY: the single-sampled image is in TRANSFER_DST layout
        self.rec.commands(move |device, command| unsafe {
            device.cmd_clear_color_image(
                command,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearColorValue { float32: [0.0; 4] },
                &[crate::context::range(vk::ImageAspectFlags::COLOR)],
            )
        });
        Ok(())
    }

    /// A resolve's clears over `rect` of colour target `target_key` and of the depth target
    /// at RB_DEPTH_INFO's base as wide (`clear_color`, `clear_depth`; RB_COLOR_CLEAR,
    /// RB_DEPTH_CLEAR)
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
            let value = bus.registers().get(RB_DEPTH_CLEAR);
            let floating = bus.registers().get(reg::RB_DEPTH_INFO) & DEPTH_FLOAT != 0;
            let depth = crate::depth_color::clear_depth(value, floating);
            if debug().log_resolves && self.log.len() < 4000 {
                let base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
                self.log.push(format!(
                    "  depth clear {depth} ({value:08X}) of ({base:03X}, {}) rect {:?}",
                    target_key.pitch, rect
                ));
            }
            // The target made if it is new; the clear waits for the next pass on it
            let base = bus.registers().get(reg::RB_DEPTH_INFO) & 0xFFF;
            let samples = target_key.samples.max(1);
            let key = (base, target_key.pitch, samples);
            if !self.depth_targets.contains_key(&key) {
                self.depth_target_with_pending_clears(
                    bus,
                    target_key.pitch,
                    samples,
                    DEPTH_LAYOUT,
                )?;
            }
            // The clear comes after colour drawn there: the colour is no longer the bits
            self.colour_over_depth.remove(&key);
            self.pending_depth_clears.push(PendingDepthClear {
                key,
                rect,
                depth,
                stencil: value & 0xFF,
            });
        }
        if clear_color {
            let value = bus.registers().get(reg::RB_COLOR_CLEAR);
            let source = (bus.registers().get(reg::RB_COPY_CONTROL) & 3) as usize;
            let raw_format = (bus.registers().get(COLOR_INFO_REGISTERS[source]) >> 16) & 0xF;
            let color = clear_color_for_format(raw_format, value);
            if debug().log_resolves && self.log.len() < 4000 {
                self.log.push(format!(
                    "  color clear fmt {raw_format} ({value:08X}) -> {color:?} of ({:03X}, {}) rect {rect:?}",
                    target_key.base, target_key.pitch
                ));
            }
            // Most resolves go on drawing to the target: the clear waits for that pass
            self.pending_clears.push(PendingClear {
                key: target_key,
                rect,
                color,
            });
        }
        Ok(())
    }

    /// A pending clear in a rendering pass of its own
    pub(super) fn clear_color_now(&mut self, clear: PendingClear) -> Result<(), String> {
        self.end_pass(PassEnd::ClearColor);
        self.transition(clear.key, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
        let target = self.targets.get_mut(&clear.key).expect("made");
        clear.recorded_on(target);
        let image = &target.image;
        let view = image.view;
        // The whole image: cleared as the pass begins, nothing loaded only to be overwritten
        let whole = clear.rect.offset.x == 0
            && clear.rect.offset.y == 0
            && clear.rect.extent.width >= image.width
            && clear.rect.extent.height >= image.height;
        let dependency = target.rendering_access(!whole);
        self.clear_passes[1] += 1;
        let (rect, attachment, area) = (clear.rect, clear.attachment(0), clear.area());
        self.rec.commands(move |device, command| {
            attachment_sync::record(device, command, &[dependency]);
            let attachments = [vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(if whole {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                })
                .clear_value(attachment.clear_value)
                .store_op(vk::AttachmentStoreOp::STORE)];
            // SAFETY: a rendering pass of its own around the clear, the image in that layout
            unsafe {
                device.cmd_begin_rendering(
                    command,
                    &vk::RenderingInfo::default()
                        .render_area(rect)
                        .layer_count(1)
                        .color_attachments(&attachments),
                );
                if !whole {
                    device.cmd_clear_attachments(command, &[attachment], &[area]);
                }
                device.cmd_end_rendering(command);
            }
        });
        Ok(())
    }

    /// A pending depth clear in a rendering pass of its own
    pub(super) fn clear_depth_now(&mut self, clear: PendingDepthClear) {
        self.end_pass(PassEnd::ClearDepth);
        let view = self.depth_layout(clear.key, DEPTH_LAYOUT);
        let target = self.depth_targets.get_mut(&clear.key).expect("made");
        let image = &target.image;
        let whole = clear.rect.offset.x == 0
            && clear.rect.offset.y == 0
            && clear.rect.extent.width >= image.width
            && clear.rect.extent.height >= image.height;
        let dependency = target.rendering_access(!whole);
        self.clear_passes[0] += 1;
        let (rect, attachment, area) = (clear.rect, clear.attachment(), clear.area());
        self.rec.commands(move |device, command| {
            attachment_sync::record(device, command, &[dependency]);
            let depth = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(DEPTH_LAYOUT)
                .load_op(if whole {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                })
                .clear_value(attachment.clear_value)
                .store_op(vk::AttachmentStoreOp::STORE);
            // SAFETY: a rendering pass of its own around the clear, the image in that layout
            unsafe {
                device.cmd_begin_rendering(
                    command,
                    &vk::RenderingInfo::default()
                        .render_area(rect)
                        .layer_count(1)
                        .depth_attachment(&depth)
                        .stencil_attachment(&depth),
                );
                if !whole {
                    device.cmd_clear_attachments(command, &[attachment], &[area]);
                }
                device.cmd_end_rendering(command);
            }
        });
    }

    /// Clears now what is pending for depth target `key` (all: None), in the order asked for
    pub(super) fn flush_depth_clears(
        &mut self,
        key: Option<(u32, u32, u32)>,
    ) -> Result<(), String> {
        if self
            .pending_depth_as_color
            .as_ref()
            .is_some_and(|pending| key.is_none_or(|k| pending.depth_key == k))
        {
            self.flush_depth_as_color()?;
        }
        let mut index = 0;
        while index < self.pending_depth_clears.len() {
            if key.is_some_and(|key| self.pending_depth_clears[index].key != key) {
                index += 1;
                continue;
            }
            let clear = self.pending_depth_clears.remove(index);
            self.clear_depth_now(clear);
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
