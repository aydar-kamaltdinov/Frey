// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Prepares the front buffer for Vulkan presentation or for a host readback, with the
//! guest display controller's gamma ramp applied in both paths.

use ash::vk;
use frey_gpu::bus::GpuBus;
use frey_gpu::renderer::FrameInfo;

use super::{texel_bytes, PassEnd, VulkanRenderer};
use crate::context::{layers, Image};

pub(super) struct GradedImage {
    pub(super) image: Image,
    layout: vk::ImageLayout,
}

pub(super) struct Readback {
    pub(super) info: FrameInfo,
    pub(super) format: vk::Format,
}

/// Changes of the front buffer logged at most (a title flipping between two images is one
/// change; one swapping a new image each frame would flood the log)
const FRONT_BUFFER_CHANGES_LOGGED: u32 = 64;

impl VulkanRenderer {
    /// Logs a swap showing an image neither of the two swaps before it showed: its address,
    /// and whether an output holds it, holds it whole and current, or is missing (then the
    /// frame is not shown). Logs too when the swaps start or stop showing images nothing
    /// wrote since they were last shown (the screen stands still).
    pub(super) fn log_front_buffer(&mut self, base: u32) {
        let address = frey_gpu::bus::physical_address(base);
        let version = self
            .resolved
            .get(&address)
            .map_or(0, |resolved| resolved.version);
        let before = self
            .shown_front_buffers
            .iter()
            .find(|(shown, _)| *shown == address)
            .map(|(_, version)| *version);
        self.shown_front_buffers = [(address, version), self.shown_front_buffers[0]];
        if self.front_buffer_changes >= FRONT_BUFFER_CHANGES_LOGGED {
            return;
        }
        if let Some(before) = before {
            let unchanged = before == version;
            if unchanged != self.front_buffer_unchanged {
                self.front_buffer_unchanged = unchanged;
                self.front_buffer_changes += 1;
                eprintln!(
                    "frame {}: the swap shows {address:08X} (version {version}), {}",
                    self.frames,
                    match unchanged {
                        true => "not written since it was last shown: the screen stands still",
                        false => "written again: the screen moves",
                    }
                );
            }
            return;
        }
        self.front_buffer_changes += 1;
        let state = match self.resolved.get(&address) {
            None => "no output holds it: the frame is not shown".to_string(),
            Some(resolved) if resolved.layout == vk::ImageLayout::UNDEFINED => {
                "its output was never written: the frame is not shown".to_string()
            }
            Some(resolved) => format!(
                "the output {}x{} {:?}, version {}{}",
                resolved.image.width,
                resolved.image.height,
                resolved.image.format,
                resolved.version,
                match resolved.stale.is_empty() {
                    true => "",
                    false => ", with bytes another output wrote since (not shown)",
                }
            ),
        };
        eprintln!(
            "frame {}: the swap shows {address:08X}: {state}",
            self.frames
        );
    }

    /// Sends a changed host window to the recorder, which owns its Vulkan swapchain.
    pub(super) fn update_presenter(&mut self) {
        // The swapchain lives on the recording thread (it presents on the queue it submits
        // to): a new or gone window is handed to it; it remakes a stale swapchain itself
        if let Some((changes, window)) = crate::present::changed_window(self.window_changes) {
            self.window_changes = changes;
            self.end_pass(PassEnd::Present);
            self.rec.window(changes, window);
        }
    }

    /// Blits the front buffer into the next swapchain image; the next submission presents it.
    /// False when there is no presenter or nothing to show (the frame is not presented).
    pub(super) fn present_front_buffer(&mut self, bus: &mut dyn GpuBus, base: u32) -> bool {
        if base == 0 || !self.rec.presenting() {
            return false;
        }
        let address = frey_gpu::bus::physical_address(base);
        let Some(resolved) = self.resolved.get(&address) else {
            return false;
        };
        if resolved.layout == vk::ImageLayout::UNDEFINED {
            return false;
        }
        // In the app's log, once per address and size: the image a swap shows
        {
            static SHOWN: std::sync::Mutex<Vec<(u32, u32, u32)>> =
                std::sync::Mutex::new(Vec::new());
            let key = (address, resolved.image.width, resolved.image.height);
            let mut shown = SHOWN.lock().unwrap_or_else(|p| p.into_inner());
            if shown.len() < 64 && !shown.contains(&key) {
                shown.push(key);
                eprintln!(
                    "frame {}: the screen shows the output {address:08X} ({}x{} {:?})",
                    self.frames, resolved.image.width, resolved.image.height, resolved.image.format
                );
            }
        }
        self.end_pass(PassEnd::Present);
        let graded = self.grade(bus, address);
        let resolved = self.resolved.get_mut(&address).expect("found");
        let (width, height) = (resolved.image.width, resolved.image.height);
        let source = match graded {
            Some(image) => image,
            None => {
                self.rec.barrier(
                    resolved.image.image,
                    resolved.image.aspect,
                    resolved.layout,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                );
                resolved.layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                self.resolved_states += 1;
                resolved.image.image
            }
        };
        // The recording thread acquires the swapchain image, blits and presents after the
        // submission (a frame with no free image is not shown)
        self.rec.present(crate::recorder::PresentOp {
            frame: self.frames,
            source,
            width,
            height,
            fallback: vk::Extent2D { width, height },
        });
        true
    }

    /// The front buffer at `address` through the display gamma ramp into `graded` (made or
    /// remade to its size), uploading the ramp when it changed. The graded image, in
    /// TRANSFER_SRC_OPTIMAL, or None when the pass could not be recorded (the plain blit shows).
    fn grade(&mut self, bus: &mut dyn GpuBus, address: u32) -> Option<vk::Image> {
        // Halo 3 scans out the bits of a 7e3 resolve as 2:10:10:10. Restore them in
        // the same pass as the LUT, even when the LUT itself is the identity.
        let float10_alias = self.resolved.get(&address)?.float10_alias;
        if !float10_alias && !self.ramp_changes_picture(bus) {
            return None;
        }
        let generation = bus.registers().gamma_generation();
        let kind = scanout_kind(bus);
        if self
            .ramp_image
            .as_ref()
            .is_none_or(|(_, seen, seen_kind)| *seen != generation || *seen_kind != kind)
        {
            // Debugging without gamma still needs the original ten-bit indices.
            let texels = if gamma_disabled() {
                frey_gpu::display::GammaLut::default().rgb16(frey_gpu::display::LutKind::Pwl)
            } else {
                bus.registers().gamma().rgb16(kind)
            };
            let staging = self.pooled_buffer(crate::gamma::RAMP_BYTES).ok()?;
            let image = crate::gamma::upload_ramp(&self.context, &texels, &staging);
            let staging_buffer = staging.buffer;
            self.garbage.buffers.push(staging);
            let image = image.ok()?;
            let ramp = image.image;
            self.rec.commands(move |device, command| {
                crate::gamma::record_ramp_upload(device, command, ramp, staging_buffer)
            });
            if let Some((old, ..)) = self.ramp_image.replace((image, generation, kind)) {
                self.discard_image(old);
            }
        }
        let (width, height) = {
            let resolved = self.resolved.get(&address)?;
            (resolved.image.width, resolved.image.height)
        };
        if self
            .graded
            .as_ref()
            .is_none_or(|graded| graded.image.width != width || graded.image.height != height)
        {
            let image = self
                .context
                .image(
                    width,
                    height,
                    crate::gamma::OUTPUT_FORMAT,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                    vk::ImageAspectFlags::COLOR,
                )
                .ok()?;
            let graded = GradedImage {
                image,
                layout: vk::ImageLayout::UNDEFINED,
            };
            if let Some(old) = self.graded.replace(graded) {
                self.discard_image(old.image);
            }
        }
        let resolved = self.resolved.get_mut(&address)?;
        self.rec.barrier(
            resolved.image.image,
            resolved.image.aspect,
            resolved.layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        resolved.layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let source = resolved.image.view;
        let (ramp, graded) = (self.ramp_image.as_ref()?.0.view, self.graded.as_mut()?);
        let (target, target_view, width, height) = (
            graded.image.image,
            graded.image.view,
            graded.image.width,
            graded.image.height,
        );
        let pass = self.gamma_pass;
        let set = self
            .slot
            .descriptors
            .allocate(
                self.context.vk(),
                &mut self.slot_pools_added,
                |device, pool| pass.set(device, pool, self.sampler, source, ramp),
            )
            .ok()?;
        let previous_layout =
            std::mem::replace(&mut graded.layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        self.rec.commands(move |device, command| {
            pass.record(
                device,
                command,
                set,
                target,
                target_view,
                previous_layout,
                width,
                height,
                float10_alias,
            )
        });
        Some(target)
    }

    /// Whether the display gamma ramp scanout uses now changes the picture (not the identity)
    fn ramp_changes_picture(&mut self, bus: &mut dyn GpuBus) -> bool {
        if gamma_disabled() {
            return false;
        }
        let generation = bus.registers().gamma_generation();
        let kind = scanout_kind(bus);
        if let Some((seen, seen_kind, changes)) = self.ramp_cache {
            if seen == generation && seen_kind == kind {
                return changes;
            }
        }
        let changes = !bus.registers().gamma().is_identity(kind);
        self.ramp_cache = Some((generation, kind, changes));
        changes
    }

    pub(super) fn copy_front_buffer(&mut self, bus: &mut dyn GpuBus, base: u32) {
        if base == 0 {
            return;
        }
        let address = frey_gpu::bus::physical_address(base);
        let Some(resolved) = self.resolved.get(&address) else {
            return;
        };
        if resolved.layout == vk::ImageLayout::UNDEFINED {
            return;
        }
        let (width, height, source_format) = (
            resolved.image.width,
            resolved.image.height,
            resolved.image.format,
        );
        self.end_pass(PassEnd::Present);
        let graded = self.grade(bus, address);
        let format = if graded.is_some() {
            crate::gamma::OUTPUT_FORMAT
        } else {
            source_format
        };
        let size = (width * height * texel_bytes(format)) as u64;
        if self.slot.present.as_ref().is_none_or(|b| b.size < size) {
            if let Some(old) = self.slot.present.take() {
                self.garbage.buffers.push(old);
            }
            match self
                .context
                .buffer(size, vk::BufferUsageFlags::TRANSFER_DST, true)
            {
                Ok(buffer) => self.slot.present = Some(buffer),
                Err(_) => return,
            }
        }
        let region = vk::BufferImageCopy::default()
            .image_subresource(layers(vk::ImageAspectFlags::COLOR))
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        let buffer = self.slot.present.as_ref().expect("made").buffer;
        let readback = Readback {
            info: FrameInfo {
                sequence: self.frames,
                width,
                height,
            },
            format,
        };
        if let Some(image) = graded {
            // SAFETY: the graded image is in TRANSFER_SRC layout and the buffer holds `size` bytes
            self.rec.commands(move |device, command| unsafe {
                device.cmd_copy_image_to_buffer(
                    command,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer,
                    &[region],
                )
            });
            self.presenting = Some(readback);
            return;
        }
        let resolved = self.resolved.get_mut(&address).expect("found");
        let layout = resolved.layout;
        self.rec.barrier(
            resolved.image.image,
            resolved.image.aspect,
            layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        // SAFETY: the image is in TRANSFER_SRC layout and the buffer holds `size` bytes
        let image = resolved.image.image;
        self.rec.commands(move |device, command| unsafe {
            device.cmd_copy_image_to_buffer(
                command,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer,
                &[region],
            )
        });
        self.rec.barrier(
            resolved.image.image,
            resolved.image.aspect,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            layout,
        );
        self.presenting = Some(readback);
    }
}

fn gamma_disabled() -> bool {
    env_once!("FREY_NO_GAMMA").is_some()
}

/// The display table scanout uses (`GammaLut::scanout_kind`). Debugging (env
/// FREY_GAMMA_KIND=pwl|table): that table whatever the display controller says, to test which
/// one the title means
fn scanout_kind(bus: &mut dyn GpuBus) -> frey_gpu::display::LutKind {
    use frey_gpu::display::{GammaLut, LutKind};
    static FORCED: std::sync::OnceLock<Option<LutKind>> = std::sync::OnceLock::new();
    let forced = *FORCED.get_or_init(|| match std::env::var("FREY_GAMMA_KIND").as_deref() {
        Ok("pwl") => Some(LutKind::Pwl),
        Ok("table") => Some(LutKind::Table),
        _ => None,
    });
    forced.unwrap_or_else(|| {
        GammaLut::scanout_kind(bus.registers().get(frey_gpu::display::D1GRPH_CONTROL))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::Resolved;
    use crate::resolve_memory::Layout;
    use frey_gpu::display::{
        DC_LUT_30_COLOR, DC_LUT_RW_INDEX, DC_LUT_RW_MODE, DC_LUT_WRITE_EN_MASK,
    };
    use frey_gpu::registers::Registers;

    #[derive(Default)]
    struct Bus(Registers);

    impl GpuBus for Bus {
        fn read_physical(&mut self, _: u32) -> u32 {
            0
        }

        fn write_physical(&mut self, _: u32, _: u32) {}

        fn registers(&mut self) -> &mut Registers {
            &mut self.0
        }
    }

    #[test]
    #[ignore = "needs a Vulkan device"]
    fn gamma_output_is_reused_after_the_previous_frame_copy() {
        let mut renderer = VulkanRenderer::new().expect("Vulkan device");
        let mut bus = Bus::default();
        bus.0.set(DC_LUT_RW_MODE / 4, 0);
        bus.0.set(DC_LUT_RW_INDEX / 4, 0);
        bus.0.set(DC_LUT_WRITE_EN_MASK / 4, 7);
        for _ in 0..256 {
            bus.0.set(DC_LUT_30_COLOR / 4, 0x3ff << 20);
        }
        assert!(renderer.ramp_changes_picture(&mut bus));

        let base = 0x1000;
        let image = renderer
            .context
            .image(
                2,
                2,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::COLOR,
            )
            .unwrap();
        renderer.clear_new_image(image.image);
        renderer.resolved.insert(
            base,
            Resolved::new(
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                1,
                Layout {
                    base,
                    pitch: 2,
                    height: 2,
                    texel_bytes: 4,
                },
            ),
        );

        renderer.frames = 7;
        renderer.copy_front_buffer(&mut bus, base);
        renderer.flush().unwrap();
        renderer.frames = 8;
        renderer.copy_front_buffer(&mut bus, base);
        renderer.retire_oldest().unwrap();

        use frey_gpu::renderer::Renderer;
        let mut pixels = Vec::new();
        let first = renderer.latest_frame_after(Some(6), &mut pixels).unwrap();
        assert_eq!((first.sequence, first.width, first.height), (7, 2, 2));
        assert!(pixels
            .chunks_exact(4)
            .all(|pixel| pixel[..3] == [255, 0, 0]));
        assert!(renderer.latest_frame_after(Some(7), &mut pixels).is_none());
        assert_eq!(pixels.len(), 16);

        renderer.finish().unwrap();
        let second = renderer.latest_frame_after(Some(7), &mut pixels).unwrap();
        assert_eq!((second.sequence, second.width, second.height), (8, 2, 2));
        assert!(pixels
            .chunks_exact(4)
            .all(|pixel| pixel[..3] == [255, 0, 0]));
    }
}
