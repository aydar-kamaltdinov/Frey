// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! EDRAM colour and depth targets, their views, and single-sampled MSAA resolves.

use super::*;

impl VulkanRenderer {
    /// Clears a new colour image to zero and leaves it in TRANSFER_DST layout. New images hold
    /// whatever the memory held: zeros under MoltenVK, old frames' bytes on Adreno, which a read
    /// before the first write shows as noise (Fable II's title, a band right of centre, only on
    /// the phone)
    pub(super) fn clear_new_image(&mut self, image: vk::Image) {
        self.clear_color_image(image, vk::ImageLayout::UNDEFINED);
    }

    pub(super) fn clear_color_image(&mut self, image: vk::Image, layout: vk::ImageLayout) {
        self.end_pass(PassEnd::NewImageCleared);
        // Debugging (env FREY_NEW_IMAGE_VALUE=<float>): new images cleared to that value instead
        // of zero, to show regions a frame reads without writing them (stale in a long run)
        static VALUE: std::sync::OnceLock<[f32; 4]> = std::sync::OnceLock::new();
        let value = *VALUE.get_or_init(|| {
            let text = std::env::var("FREY_NEW_IMAGE_VALUE").unwrap_or_default();
            let parts: Vec<f32> = text.split(',').filter_map(|v| v.parse().ok()).collect();
            match parts.len() {
                1 => [parts[0]; 4],
                4 => [parts[0], parts[1], parts[2], parts[3]],
                _ => [0.0; 4],
            }
        });
        self.rec.commands(move |device, command| {
            image_barrier(
                device,
                command,
                image,
                vk::ImageAspectFlags::COLOR,
                layout,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            // SAFETY: the image is in TRANSFER_DST layout
            unsafe {
                device.cmd_clear_color_image(
                    command,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &vk::ClearColorValue { float32: value },
                    &[crate::context::range(vk::ImageAspectFlags::COLOR)],
                )
            };
        });
    }
    /// Clears a newly allocated MSAA color attachment via dynamic rendering `LOAD_OP_CLEAR`
    /// (`vkCmdClearColorImage` is forbidden on multisampled images by the Vulkan spec).
    pub(super) fn clear_new_msaa_image(
        &mut self,
        image: vk::Image,
        view: vk::ImageView,
        width: u32,
        height: u32,
    ) {
        self.end_pass(PassEnd::NewImageCleared);
        let rect = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D { width, height },
        };
        self.rec.commands(move |device, command| {
            image_barrier(
                device,
                command,
                image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            );
            let attachments = [vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.0; 4] },
                })
                .store_op(vk::AttachmentStoreOp::STORE)];
            // SAFETY: fresh MSAA attachment in COLOR_ATTACHMENT_OPTIMAL layout
            unsafe {
                device.cmd_begin_rendering(
                    command,
                    &vk::RenderingInfo::default()
                        .render_area(rect)
                        .layer_count(1)
                        .color_attachments(&attachments),
                );
                device.cmd_end_rendering(command);
            }
        });
    }
    pub(super) fn attachment_image(
        &self,
        pitch: u32,
        rows: u32,
        format: vk::Format,
        attachment: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        samples: u32,
    ) -> Result<Image, String> {
        let samples = samples.max(1);
        let mut usage =
            attachment | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        // MSAA attachments are resolved to single-sampled images (`msaa_*_resolved`) before
        // any shader reads them; keeping `SAMPLED` off MSAA attachments preserves UBWC.
        if !is_multisampled(samples) {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }
        self.context
            .image_msaa(
                pitch.max(1),
                rows,
                format,
                usage,
                aspect,
                vk::SampleCountFlags::from_raw(samples),
            )
            .map_err(|e| e.to_string())
    }
    pub(super) fn color_target_image(&self, key: TargetKey, rows: u32) -> Result<Image, String> {
        let format = color_format(key.format).expect("checked by color_target_at");
        self.attachment_image(
            key.pitch,
            rows,
            format,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
            vk::ImageAspectFlags::COLOR,
            key.samples,
        )
    }
    pub(super) fn depth_target_image(
        &self,
        pitch: u32,
        samples: u32,
        rows: u32,
    ) -> Result<Image, String> {
        self.attachment_image(
            pitch,
            rows,
            DEPTH_FORMAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            DEPTH_STENCIL,
            samples,
        )
    }
    /// Clears a grown single-sampled depth image via `LOAD_OP_CLEAR` and leaves it in
    /// `TRANSFER_DST_OPTIMAL` so `copy_target_prefix` can copy the earlier top rows over it.
    pub(super) fn clear_new_depth_image(&mut self, image: &Image, depth: f32, stencil: u32) {
        self.end_pass(PassEnd::NewImageCleared);
        let (handle, view, width, height) = (image.image, image.view, image.width, image.height);
        let rect = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D { width, height },
        };
        self.rec.commands(move |device, command| {
            image_barrier(
                device,
                command,
                handle,
                DEPTH_STENCIL,
                vk::ImageLayout::UNDEFINED,
                DEPTH_LAYOUT,
            );
            let attachment = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(DEPTH_LAYOUT)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue { depth, stencil },
                })
                .store_op(vk::AttachmentStoreOp::STORE);
            // SAFETY: fresh single-sampled depth image in DEPTH_LAYOUT.
            unsafe {
                device.cmd_begin_rendering(
                    command,
                    &vk::RenderingInfo::default()
                        .render_area(rect)
                        .layer_count(1)
                        .depth_attachment(&attachment)
                        .stencil_attachment(&attachment),
                );
                device.cmd_end_rendering(command);
            }
            image_barrier(
                device,
                command,
                handle,
                DEPTH_STENCIL,
                DEPTH_LAYOUT,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
        });
    }
    /// Copies `0..extent.height` of `src` into `dst` (already cleared in `TRANSFER_DST_OPTIMAL`).
    pub(super) fn copy_target_prefix(
        &mut self,
        src: vk::Image,
        aspect: vk::ImageAspectFlags,
        from: vk::ImageLayout,
        extent: vk::Extent2D,
        dst: vk::Image,
    ) {
        self.rec.commands(move |device, command| {
            image_barrier(
                device,
                command,
                src,
                aspect,
                from,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
            image_barrier(
                device,
                command,
                dst,
                aspect,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            let subresource = layers(aspect);
            let region = vk::ImageCopy::default()
                .src_subresource(subresource)
                .dst_subresource(subresource)
                .extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                });
            // SAFETY: `src` and `dst` are single-sampled in transfer layouts and `extent` fits both.
            unsafe {
                device.cmd_copy_image(
                    command,
                    src,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
        });
    }
    pub(super) fn target(&mut self, key: TargetKey) -> Result<&mut Target, String> {
        self.target_rows(key, 1)
    }
    pub(super) fn target_rows(&mut self, key: TargetKey, rows: u32) -> Result<&mut Target, String> {
        let samples = key.samples.max(1);
        let wanted = wanted_target_rows(rows, samples);
        if !self.targets.contains_key(&key) {
            let image = self.color_target_image(key, wanted)?;
            let layout = if samples > 1 {
                self.clear_new_msaa_image(image.image, image.view, image.width, image.height);
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            } else {
                self.clear_new_image(image.image);
                vk::ImageLayout::TRANSFER_DST_OPTIMAL
            };
            self.targets.insert(
                key,
                Target {
                    image,
                    layout,
                    attachment_store: attachment_sync::AttachmentStore::pending(samples > 1),
                    drawn_height: 0,
                    has_float10: false,
                    float_depth: false,
                },
            );
        } else if self.targets[&key].image.height < wanted {
            self.grow_color_target(key, wanted)?;
        }
        Ok(self.targets.get_mut(&key).expect("present"))
    }
    pub(super) fn grow_color_target(&mut self, key: TargetKey, wanted: u32) -> Result<(), String> {
        let old = &self.targets[&key];
        if old.image.height >= wanted {
            return Ok(());
        }
        let (src, aspect, from) = (old.image.image, old.image.aspect, old.layout);
        let extent = vk::Extent2D {
            width: old.image.width,
            height: old.image.height,
        };
        let image = self.color_target_image(key, wanted)?;
        self.clear_new_image(image.image);
        self.copy_target_prefix(src, aspect, from, extent, image.image);
        for clear in &mut self.pending_clears {
            if clear.key == key
                && clear.rect.offset == vk::Offset2D::default()
                && clear.rect.extent.width >= extent.width
                && clear.rect.extent.height >= extent.height
                && clear.color == [0.0; 4]
            {
                clear.rect.extent.height = wanted;
            }
        }
        let entry = self.targets.get_mut(&key).expect("present");
        entry.layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        entry.attachment_store = attachment_sync::AttachmentStore::pending(false);
        let old_image = std::mem::replace(&mut entry.image, image);
        self.discard_image(old_image);
        self.previous_draw_textures = None;
        self.last_textures = None;
        self.target_grows[0] += 1;
        Ok(())
    }
    pub(super) fn depth_rows(&mut self, key: DepthKey, rows: u32) -> Result<(), String> {
        let (pitch, samples) = (key.1, key.2.max(1));
        let key = (key.0, pitch, samples, key.3);
        let wanted = wanted_target_rows(rows, samples);
        if !self.depth_targets.contains_key(&key) {
            let (depth, stencil) = initial_depth_value();
            let image = self.depth_target_image(pitch, samples, wanted)?;
            self.depth_targets.insert(
                key,
                Target {
                    image,
                    layout: vk::ImageLayout::UNDEFINED,
                    attachment_store: Default::default(),
                    drawn_height: 0,
                    has_float10: false,
                    float_depth: false,
                },
            );
            self.pending_depth_clears.insert(
                0,
                PendingDepthClear {
                    key,
                    rect: vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent: vk::Extent2D {
                            width: pitch.max(1),
                            height: wanted,
                        },
                    },
                    depth,
                    stencil,
                    aspects: DEPTH_STENCIL,
                },
            );
        } else if self.depth_targets[&key].image.height < wanted {
            self.grow_depth_target(key, wanted)?;
        }
        Ok(())
    }
    pub(super) fn grow_depth_target(&mut self, key: DepthKey, wanted: u32) -> Result<(), String> {
        if self.depth_targets[&key].image.height >= wanted {
            return Ok(());
        }
        self.end_pass(PassEnd::DepthLayout);
        let (_, pitch, samples, _) = key;
        let image = self.depth_target_image(pitch, samples, wanted)?;
        if let Some(views) = self.depth_views.remove(&key) {
            self.garbage.attachment_views.extend(views);
        }
        let old = &self.depth_targets[&key];
        let (src, aspect, from) = (old.image.image, old.image.aspect, old.layout);
        let extent = vk::Extent2D {
            width: old.image.width,
            height: old.image.height,
        };
        for clear in &mut self.pending_depth_clears {
            if clear.key == key
                && clear.rect.offset == vk::Offset2D::default()
                && clear.rect.extent.width >= extent.width
                && clear.rect.extent.height >= extent.height
            {
                clear.rect.extent.height = wanted;
            }
        }
        if from != vk::ImageLayout::UNDEFINED {
            let (depth, stencil) = initial_depth_value();
            self.clear_new_depth_image(&image, depth, stencil);
            self.copy_target_prefix(src, aspect, from, extent, image.image);
            let entry = self.depth_targets.get_mut(&key).expect("present");
            entry.layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
            entry.attachment_store = Default::default();
            self.last_textures = None;
        }
        let old_image = std::mem::replace(
            &mut self.depth_targets.get_mut(&key).expect("present").image,
            image,
        );
        self.discard_image(old_image);
        self.target_grows[1] += 1;
        Ok(())
    }
    /// The depth buffer at RB_DEPTH_INFO's base for a target `pitch` wide with `samples`, in `layout`.
    pub(super) fn depth_target(
        &mut self,
        bus: &mut dyn GpuBus,
        pitch: u32,
        samples: u32,
        layout: vk::ImageLayout,
    ) -> Result<vk::ImageView, String> {
        let key = Self::depth_key_now(bus, pitch, samples);
        // Whatever reads or writes it next sees the clears asked for before
        self.flush_depth_clears(Some(key))?;
        self.depth_target_with_pending_clears(bus, pitch, samples, layout)
    }
    /// `depth_target` without recording its pending clears first: for the draw pass that
    /// records them inside itself and for the clears' own passes
    pub(super) fn depth_target_with_pending_clears(
        &mut self,
        bus: &mut dyn GpuBus,
        pitch: u32,
        samples: u32,
        layout: vk::ImageLayout,
    ) -> Result<vk::ImageView, String> {
        self.depth_layout_rows(Self::depth_key_now(bus, pitch, samples), 1, layout)
    }
    /// The depth buffer the registers name now (RB_DEPTH_INFO's base, RB_SURFACE_INFO's
    /// sample count), `pitch` wide in an image of `samples` hardware samples
    pub(super) fn depth_key_now(bus: &mut dyn GpuBus, pitch: u32, samples: u32) -> DepthKey {
        let r = bus.registers();
        (
            r.get(reg::RB_DEPTH_INFO) & 0xFFF,
            pitch,
            samples.max(1),
            (r.get(reg::RB_SURFACE_INFO) >> 16) & 3,
        )
    }
    pub(super) fn depth_layout_rows(
        &mut self,
        key: DepthKey,
        rows: u32,
        layout: vk::ImageLayout,
    ) -> Result<vk::ImageView, String> {
        let key = (key.0, key.1, key.2.max(1), key.3);
        self.depth_rows(key, rows)?;
        Ok(self.depth_layout(key, layout))
    }
    /// The existing depth target `key` put into `layout`; its view
    pub(super) fn depth_layout(&mut self, key: DepthKey, layout: vk::ImageLayout) -> vk::ImageView {
        if self.depth_targets[&key].layout != layout {
            self.end_pass(PassEnd::DepthLayout);
        }
        let target = self.depth_targets.get_mut(&key).expect("made");
        if target.layout != layout {
            let from = target.layout;
            target.layout = layout;
            target.attachment_store.layout_changed();
            self.rec
                .barrier(target.image.image, DEPTH_STENCIL, from, layout);
        }
        target.image.view
    }
    pub(super) fn transition(
        &mut self,
        key: TargetKey,
        layout: vk::ImageLayout,
    ) -> Result<(), String> {
        self.transition_rows(key, 1, layout)
    }
    pub(super) fn transition_rows(
        &mut self,
        key: TargetKey,
        rows: u32,
        layout: vk::ImageLayout,
    ) -> Result<(), String> {
        if layout != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
            self.flush_clears(Some(key))?;
        }
        if self.target_rows(key, rows)?.layout != layout {
            self.end_pass(PassEnd::TargetLayout);
        }
        let target = self.target_rows(key, rows)?;
        // A whole transfer clear can follow the storage initialization in the same layout.
        // The second write still needs its own dependency.
        if target.layout != layout || layout == vk::ImageLayout::TRANSFER_DST_OPTIMAL {
            let from = target.layout;
            target.layout = layout;
            target.attachment_store.layout_changed();
            let (image, aspect) = (target.image.image, target.image.aspect);
            self.rec.barrier(image, aspect, from, layout);
        }
        Ok(())
    }
    /// Views of the depth target `key`'s depth and of its stencil, made once.
    /// For MSAA depth targets (`key.2 > 1`), views are created on its single-sampled resolve image.
    pub(super) fn depth_views(&mut self, key: DepthKey) -> Result<[vk::ImageView; 2], String> {
        if let Some(&views) = self.depth_views.get(&key) {
            return Ok(views);
        }
        let image = if key.2 > 1 {
            self.msaa_depth_resolved[&key].image.image
        } else {
            self.depth_targets[&key].image.image
        };
        let view = |aspect: vk::ImageAspectFlags| {
            // SAFETY: a view of a live image; destroyed in Drop
            unsafe {
                self.context.vk().create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(DEPTH_FORMAT)
                        .subresource_range(crate::context::range(aspect)),
                    None,
                )
            }
            .map_err(|e| e.to_string())
        };
        let views = [
            view(vk::ImageAspectFlags::DEPTH)?,
            view(vk::ImageAspectFlags::STENCIL)?,
        ];
        self.depth_views.insert(key, views);
        Ok(views)
    }
    /// `view` with its channels picked as `channels` says (`xenos_formats::output_channels`):
    /// itself when that is each its own, else a view of the same image with a component
    /// mapping, kept until the image goes (`drop_channel_views`)
    pub(super) fn channel_view(
        &mut self,
        view: SampledView,
        channels: [u32; 4],
    ) -> Result<SampledView, String> {
        if channels == crate::xenos_formats::OUTPUT_CHANNELS_OWN {
            return Ok(view);
        }
        let key = (view.image, view.format, channels);
        if let Some(&handle) = self.channel_views.get(&key) {
            return Ok(SampledView { handle, ..view });
        }
        let pick = |channel: u32| match channel {
            0 => vk::ComponentSwizzle::R,
            1 => vk::ComponentSwizzle::G,
            2 => vk::ComponentSwizzle::B,
            3 => vk::ComponentSwizzle::A,
            4 => vk::ComponentSwizzle::ZERO,
            _ => vk::ComponentSwizzle::ONE,
        };
        let info = vk::ImageViewCreateInfo::default()
            .image(view.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(view.format)
            .components(vk::ComponentMapping {
                r: pick(channels[0]),
                g: pick(channels[1]),
                b: pick(channels[2]),
                a: pick(channels[3]),
            })
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
            );
        // SAFETY: a view of a live image of ours in a format it was made with or for
        // (`Context::output_image`); destroyed with the image (`drop_channel_views`)
        let handle = unsafe { self.context.vk().create_image_view(&info, None) }
            .map_err(|error| format!("channel view: {error}"))?;
        self.channel_views.insert(key, handle);
        Ok(SampledView { handle, ..view })
    }
    /// The channel views of `image` (`channel_view`), taken out to be destroyed with it
    pub(super) fn drop_channel_views(&mut self, image: vk::Image) -> Vec<vk::ImageView> {
        let mut views = Vec::new();
        self.channel_views.retain(|&(of, _, _), &mut view| {
            let goes = of == image;
            if goes {
                views.push(view);
            }
            !goes
        });
        views
    }
    /// The view a texture reads a resolve output through: `srgb_view` when its channels are
    /// gamma (`gamma`), so they decode to linear. Either way the report says what was done: the
    /// sRGB curve stands in for the Xenos piecewise gamma curve, and an output without an sRGB
    /// view is read undecoded
    pub(super) fn gamma_view(&mut self, views: Views, gamma: bool) -> SampledView {
        if !gamma {
            return views.view;
        }
        match views.srgb_view {
            Some(srgb) => {
                self.ignored_note(
                    "resolve output sampled with GAMMA_RGB: decoded by the sRGB curve (the Xenos piecewise gamma curve approximated)",
                );
                srgb
            }
            None => {
                self.ignored_note(
                    "resolve output sampled with GAMMA_RGB: read undecoded (no sRGB view of its format)",
                );
                views.view
            }
        }
    }
    /// Pixel rows the pass's surfaces hold in EDRAM: each runs until the next base of the pass
    /// (colour or depth) above its own, or the end of EDRAM; the fewest of them (Fable II's
    /// 1120-wide 2x MSAA scene before its depth at tile 1008: 576, its band height)
    pub(super) fn edram_rows(
        bus: &mut dyn GpuBus,
        bound: &[Option<TargetKey>; MAX_TARGETS],
        depth_base: u32,
        scale: u32,
    ) -> u32 {
        let r = bus.registers();
        let surface = r.get(reg::RB_SURFACE_INFO);
        let msaa = (surface >> 16) & 3;
        let pitch = surface & 0x3FFF;
        let rows_per_tile = if msaa == 0 {
            EDRAM_TILE_SAMPLES_TALL
        } else {
            EDRAM_TILE_SAMPLES_TALL / 2
        };
        let depth_enabled = r.get(reg::RB_DEPTHCONTROL) & 6 != 0;
        // Surfaces of the pass and the depth: at most MAX_TARGETS + 1, on the stack (a vector a
        // draw was an allocation on every draw)
        let mut bases = [(0u32, 0u32); MAX_TARGETS + 1];
        let mut count = 0;
        for target in bound.iter().flatten() {
            // 16:16:16:16, its float form and 32:32 float take 64 bits a sample
            let bits = if crate::xenos_formats::is_64bit_color_format(target.format) {
                64
            } else {
                32
            };
            bases[count] = (target.base, bits);
            count += 1;
        }
        if depth_enabled {
            bases[count] = (depth_base, 32);
            count += 1;
        }
        let bases = &bases[..count];
        let mut rows = TARGET_HEIGHT;
        for &(base, bits) in bases {
            let next = bases
                .iter()
                .map(|&(b, _)| b)
                .filter(|&b| b > base)
                .min()
                .unwrap_or(EDRAM_TILES);
            let tile_width = EDRAM_TILE_SAMPLES_WIDE * 32 / bits / if msaa == 2 { 2 } else { 1 };
            let tiles_per_row = pitch.div_ceil(tile_width).max(1);
            rows = rows.min((next - base) / tiles_per_row * rows_per_tile * scale);
        }
        rows.clamp(1, TARGET_HEIGHT)
    }
    /// The surface a depth-only draw (`MODE_DEPTH_ONLY`) covers: its depth place with the pitch
    /// and samples of RB_SURFACE_INFO. It has no colour target, so the format is not used
    pub(super) fn depth_surface(&self, bus: &mut dyn GpuBus) -> TargetKey {
        let r = bus.registers();
        let surface = r.get(reg::RB_SURFACE_INFO);
        TargetKey {
            base: r.get(reg::RB_DEPTH_INFO) & 0xFFF,
            format: 0,
            pitch: surface & 0x3FFF,
            samples: self.context.device.sample_count((surface >> 16) & 3),
            msaa: (surface >> 16) & 3,
        }
    }
    pub(super) fn surface_samples(&self, bus: &mut dyn GpuBus) -> u32 {
        let msaa = (bus.registers().get(reg::RB_SURFACE_INFO) >> 16) & 3;
        self.context.device.sample_count(msaa)
    }
    pub(super) fn color_target(&self, bus: &mut dyn GpuBus) -> Result<TargetKey, String> {
        self.color_target_at(bus, 0)
    }
    /// Render target `index` (0-3)
    pub(super) fn color_target_at(
        &self,
        bus: &mut dyn GpuBus,
        index: usize,
    ) -> Result<TargetKey, String> {
        let info = bus.registers().get(reg::COLOR_INFO_REGISTERS[index]);
        let format = color_info_format(info);
        if color_format(format).is_none() {
            return Err(format!("render target format {format}"));
        }
        let surface = bus.registers().get(reg::RB_SURFACE_INFO);
        let pitch = surface & 0x3FFF;
        let samples = self.context.device.sample_count((surface >> 16) & 3);
        Ok(TargetKey {
            base: info & 0xFFF,
            format: format_class(format),
            pitch,
            samples,
            msaa: (surface >> 16) & 3,
        })
    }
    /// Resolves `rect` of an MSAA color target (`key.samples > 1`) into a cached single-sampled
    /// image via `vkCmdResolveImage`, leaving the resolved image in `SHADER_READ_ONLY_OPTIMAL`.
    pub(super) fn resolve_msaa_color(
        &mut self,
        key: TargetKey,
        rect: vk::Rect2D,
    ) -> Result<vk::ImageView, String> {
        self.transition(key, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let src_image = self.targets[&key].image.image;
        let (width, height, format) = {
            let img = &self.targets[&key].image;
            (img.width, img.height, img.format)
        };
        if !self.msaa_color_resolved.contains_key(&key) {
            let image = self
                .context
                .image(
                    width,
                    height,
                    format,
                    vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
                    vk::ImageAspectFlags::COLOR,
                )
                .map_err(|e| e.to_string())?;
            self.msaa_color_resolved.insert(
                key,
                Target {
                    image,
                    layout: vk::ImageLayout::UNDEFINED,
                    attachment_store: Default::default(),
                    drawn_height: 0,
                    has_float10: false,
                    float_depth: false,
                },
            );
        }
        let dst = self.msaa_color_resolved.get_mut(&key).expect("inserted");
        let old_layout = dst.layout;
        dst.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let (dst_image, dst_view) = (dst.image.image, dst.image.view);
        let region = vk::ImageResolve::default()
            .src_subresource(layers(vk::ImageAspectFlags::COLOR))
            .src_offset(vk::Offset3D {
                x: rect.offset.x,
                y: rect.offset.y,
                z: 0,
            })
            .dst_subresource(layers(vk::ImageAspectFlags::COLOR))
            .dst_offset(vk::Offset3D {
                x: rect.offset.x,
                y: rect.offset.y,
                z: 0,
            })
            .extent(vk::Extent3D {
                width: rect.extent.width,
                height: rect.extent.height,
                depth: 1,
            });
        self.rec.commands(move |device, command| {
            image_barrier(
                device,
                command,
                dst_image,
                vk::ImageAspectFlags::COLOR,
                old_layout,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            // SAFETY: src is MSAA in TRANSFER_SRC, dst is TYPE_1 in TRANSFER_DST, identical format
            unsafe {
                device.cmd_resolve_image(
                    command,
                    src_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
            image_barrier(
                device,
                command,
                dst_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        });
        Ok(dst_view)
    }
    /// Resolves `rect` of an MSAA depth/stencil target (`key.2 > 1`) into a cached single-sampled
    /// `DEPTH_FORMAT` image using dynamic rendering `SAMPLE_ZERO` resolve, transitioning the
    /// resolved image to `final_layout`.
    pub(super) fn resolve_msaa_depth(
        &mut self,
        key: DepthKey,
        rect: vk::Rect2D,
        final_layout: vk::ImageLayout,
    ) -> Result<(), String> {
        self.flush_depth_clears(Some(key))?;
        let (width, height) = {
            let img = &self.depth_targets[&key].image;
            (img.width, img.height)
        };
        if !self.msaa_depth_resolved.contains_key(&key) {
            let image = self
                .context
                .image(
                    width,
                    height,
                    DEPTH_FORMAT,
                    vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::SAMPLED,
                    DEPTH_STENCIL,
                )
                .map_err(|e| e.to_string())?;
            self.msaa_depth_resolved.insert(
                key,
                Target {
                    image,
                    layout: vk::ImageLayout::UNDEFINED,
                    attachment_store: Default::default(),
                    drawn_height: 0,
                    has_float10: false,
                    float_depth: false,
                },
            );
        }
        let previous_layout = self.depth_targets[&key].layout;
        if previous_layout != DEPTH_LAYOUT {
            self.end_pass(PassEnd::DepthLayout);
        }
        let source = self.depth_targets.get_mut(&key).expect("made");
        if previous_layout != DEPTH_LAYOUT {
            source.layout = DEPTH_LAYOUT;
            source.attachment_store.layout_changed();
        }
        let src_view = source.image.view;
        let src_access = attachment_sync::DepthResolveSource {
            image: source.image.image,
            previous_layout,
            store: source.rendering_access(true),
        };
        let dst = self.msaa_depth_resolved.get_mut(&key).expect("inserted");
        let old_layout = dst.layout;
        dst.layout = final_layout;
        let (dst_image, dst_view) = (dst.image.image, dst.image.view);
        self.rec.commands(move |device, command| {
            attachment_sync::begin_depth_resolve(
                device, command, src_access, dst_image, old_layout,
            );
            let attachment = vk::RenderingAttachmentInfo::default()
                .image_view(src_view)
                .image_layout(DEPTH_LAYOUT)
                .resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO)
                .resolve_image_view(dst_view)
                .resolve_image_layout(DEPTH_LAYOUT)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            // SAFETY: dynamic rendering depth/stencil resolve with mandatory SAMPLE_ZERO mode
            unsafe {
                device.cmd_begin_rendering(
                    command,
                    &vk::RenderingInfo::default()
                        .render_area(rect)
                        .layer_count(1)
                        .depth_attachment(&attachment)
                        .stencil_attachment(&attachment),
                );
                device.cmd_end_rendering(command);
            }
            attachment_sync::end_depth_resolve(device, command, dst_image, final_layout);
        });
        Ok(())
    }
}
