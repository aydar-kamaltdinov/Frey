// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Texture descriptors for a draw, from the translated shader bindings and SQ fetch registers.
//! A hit reuses the complete descriptor set. Only a miss needs mutable slot lookup and
//! sampled-view tracking. Cache stamps always describe the state before those lookups.

use super::*;
use frey_gpu::registers::Registers;

#[derive(Clone, Copy, Default)]
struct TextureFetch {
    binding: TextureBinding,
    words: [u32; 6],
}

fn fetch_words(r: &Registers, binding: TextureBinding) -> [u32; 6] {
    r.block(reg::FETCH_CONSTANTS + 6 * binding.constant)
}

pub(super) struct LastTextures {
    shaders: (u64, u64),
    idle: [u32; 2],
    stamp: DrawTextureStamp,
    memory_only: bool,
    fetches: [TextureFetch; DRAW_TEXTURE_WORDS],
    count: usize,
    set: DrawTextures,
}

impl DrawTextureStamp {
    fn retain_slots(&self, current: &Self, slots: &mut [Option<SlotTexture>]) {
        if !current.has_epoch() || !self.matches_for_memory(current) {
            slots.fill(None);
        } else if self != current {
            // Only resolve state changed. Ordinary memory textures are still valid.
            for slot in slots {
                if slot.is_some_and(|kept| kept.texture.reuse != TextureReuse::MemoryOnly) {
                    *slot = None;
                }
            }
        }
    }
}

impl LastTextures {
    fn matches(
        &self,
        (shaders, idle): ((u64, u64), [u32; 2]),
        stamp: DrawTextureStamp,
        r: &Registers,
    ) -> bool {
        stamp.has_epoch()
            && self.shaders == shaders
            && self.idle == idle
            && (self.stamp == stamp || (self.memory_only && self.stamp.matches_for_memory(&stamp)))
            && self.fetches[..self.count]
                .iter()
                .all(|f| fetch_words(r, f.binding) == f.words)
    }
}

impl VulkanRenderer {
    pub(super) fn bind_draw_textures(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        key: &PipelineKey,
        // Pixel and vertex texture constants the draw does not sample: they may name no texture
        idle: [u32; 2],
        target_key: TargetKey,
        empty_scissor: bool,
        exporting: bool,
    ) -> Result<Option<DrawTextures>, String> {
        let shaders = (key.vertex, key.pixel);
        let stamp = DrawTextureStamp {
            stamp: self.texture_stamp(bus),
            submission: self.submissions,
        };
        let registers = bus.registers();
        if self.log_left > 0 {
            self.log_left -= 1;
            self.log
                .push(self.describe_textures(registers, draw, key, target_key));
        }
        if let Some(skip) = &debug().skip_texture {
            let skip = u32::from_str_radix(skip, 16).unwrap_or(0);
            if self.texture_bindings(key.pixel).iter().any(|&binding| {
                frey_gpu::bus::physical_address(fetch_words(registers, binding)[1] & !0xFFF) == skip
            }) {
                return Ok(None);
            }
        }

        let cached = self.previous_draw_textures.as_ref().filter(|last| {
            DRAW_TEXTURE_MEMO.with(|on| *on) && last.matches((shaders, idle), stamp, registers)
        });
        if let Some(last) = cached {
            self.draw_textures_reused += 1;
            if empty_scissor {
                self.note_empty_scissor(registers, draw, exporting);
                return Ok(None);
            }
            return Ok(Some(last.set.clone()));
        }

        // A lookup can mutate shader maps. Keep each binding with its SQ words.
        let pixel = self.texture_bindings(key.pixel);
        let vertex = self.texture_bindings(key.vertex);
        let count = pixel.len() + vertex.len();
        let mut fetches = [TextureFetch::default(); DRAW_TEXTURE_WORDS];
        for (index, &binding) in pixel.iter().chain(vertex).enumerate() {
            fetches[index] = TextureFetch {
                binding,
                words: fetch_words(registers, binding),
            };
        }
        let inputs = fetches[..count].split_at(pixel.len());
        let (views, reuse) = self.lookup_texture_slots(bus, draw, stamp, inputs, idle)?;
        // Empty scissors left for exports or debugging must still perform texture lookups.
        if empty_scissor {
            self.note_empty_scissor(bus.registers(), draw, exporting);
            return Ok(None);
        }
        let set = self.texture_set(views)?;
        // A lookup can create a resolved cube, so check eligibility after all lookups.
        let plain = reuse != TextureReuse::Unwatched
            && fetches[..count]
                .iter()
                .all(|f| self.texture_memoizable(&f.words));
        self.previous_draw_textures = plain.then(|| LastTextures {
            shaders,
            idle,
            stamp,
            memory_only: reuse == TextureReuse::MemoryOnly,
            fetches,
            count,
            set: set.clone(),
        });
        Ok(Some(set))
    }

    fn texture_bindings(&self, shader: u64) -> &[TextureBinding] {
        &self.shaders[&shader]
            .as_ref()
            .expect("ok")
            .interface()
            .texture_bindings
    }

    fn texture_set(&mut self, views: TextureViews) -> Result<DrawTextures, String> {
        self.note_sampled_views(&views);
        if self.context.device.push_descriptor.is_some() {
            return Ok(DrawTextures::Push(views.into()));
        }
        let set = match self.texture_sets.get(&views) {
            Some(&set) => set,
            None => {
                let set = self.make_set(&views)?;
                self.texture_sets.insert(views, set);
                set
            }
        };
        Ok(DrawTextures::Set(set))
    }

    fn lookup_texture_slots(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        texture_stamp: DrawTextureStamp,
        (pixel, vertex): (&[TextureFetch], &[TextureFetch]),
        [idle_pixel, idle_vertex]: [u32; 2],
    ) -> Result<(TextureViews, TextureReuse), String> {
        let mut views = [(self.blank.view, self.sampler); TEXTURE_SLOTS as usize];
        let mut reuse = TextureReuse::MemoryOnly;
        self.slot_textures_stamp
            .retain_slots(&texture_stamp, &mut self.slot_textures);

        // Pixel and vertex slots are disjoint, so each slot is visited once.
        let ps = pixel
            .iter()
            .enumerate()
            .map(|(i, t)| (i, t, "PS", idle_pixel));
        let vs = vertex.iter().enumerate().map(|(i, t)| {
            (
                shader::VERTEX_TEXTURE_FIRST as usize + i,
                t,
                "VS",
                idle_vertex,
            )
        });
        for (slot, &fetch, stage, idle) in ps.chain(vs) {
            let TextureFetch { binding, words } = fetch;
            if idle & 1 << binding.constant != 0 {
                continue;
            }
            let sampler = binding.sampler;
            let cached = self.slot_textures[slot]
                .filter(|kept| kept.sampler == sampler && kept.words == words);
            let texture = if let Some(kept) = cached {
                self.slot_textures_reused += 1;
                kept.texture
            } else {
                let texture = self.draw_texture(bus, binding, words, draw, stage)?;
                let cache =
                    texture.reuse != TextureReuse::Unwatched && self.texture_memoizable(&words);
                self.slot_textures[slot] = cache.then_some(SlotTexture {
                    words,
                    sampler,
                    texture,
                });
                texture
            };
            views[slot] = texture.binding;
            reuse = reuse.min(texture.reuse);
        }
        self.slot_textures_stamp = texture_stamp;
        Ok((views, reuse))
    }

    #[cold]
    fn describe_textures(
        &self,
        r: &Registers,
        draw: &Draw,
        key: &PipelineKey,
        target_key: TargetKey,
    ) -> String {
        let described: Vec<String> = self
            .texture_bindings(key.pixel)
            .iter()
            .map(|&texture| {
                let words = fetch_words(r, texture);
                let constant = texture.constant;
                let f = FetchConstant::decode(&words);
                let resolved = self
                    .resolved
                    .contains_key(&frey_gpu::bus::physical_address(f.base));
                format!(
                    "t{constant} {:08X?} {:08X} {}x{} fmt {}{}",
                    words,
                    frey_gpu::bus::physical_address(f.base),
                    f.width,
                    f.height,
                    f.format,
                    if resolved { " (resolve)" } else { "" }
                )
            })
            .collect();
        let state = format!(
            "indx offset {:08X} min {:08X} max {:08X} colorcontrol {:08X} blend {:08X} {:08X} {:08X} {:08X} vte {:08X}",
            r.get(reg::VGT_INDX_OFFSET),
            r.get(reg::VGT_MAX_VTX_INDX),
            r.get(reg::VGT_MIN_VTX_INDX),
            r.get(reg::RB_COLORCONTROL),
            r.get(reg::RB_BLEND_CONTROL),
            r.get(reg::RB_BLEND1_CONTROL),
            r.get(reg::RB_BLEND2_CONTROL),
            r.get(reg::RB_BLEND3_CONTROL),
            r.get(reg::PA_CL_VTE_CNTL)
        );
        format!(
            "draw {} prim {} count {} target {:03X}/{} vs {:04x} ps {:04x} blend {:08X} {state} | {}",
            self.draws,
            draw.primitive(),
            draw.count(),
            target_key.base,
            target_key.pitch,
            key.vertex & 0xFFFF,
            key.pixel & 0xFFFF,
            key.blend[0],
            described.join(", ")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn previous() -> LastTextures {
        LastTextures {
            shaders: (1, 2),
            idle: [0; 2],
            stamp: DrawTextureStamp {
                stamp: TextureStamp {
                    epoch: Some(7),
                    ..Default::default()
                },
                submission: 3,
            },
            memory_only: false,
            fetches: [TextureFetch::default(); DRAW_TEXTURE_WORDS],
            count: 2,
            set: DrawTextures::Set(vk::DescriptorSet::null()),
        }
    }

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn reused_texture_set_tracks_reads_in_each_submission() {
        use ash::vk::Handle;

        let mut renderer = VulkanRenderer::new().expect("headless Vulkan required");
        let mut views = [(renderer.blank.view, renderer.sampler); TEXTURE_SLOTS as usize];
        let sampled = renderer.blank_cube.view;
        let handle = sampled.as_raw();
        views[3].0 = sampled;
        let set = renderer.texture_set(views).unwrap();
        assert!(renderer.texture_set(views).unwrap() == set);
        assert!(renderer.sampled_views_in_submission.contains(&handle));

        renderer.flush().unwrap();
        assert!(renderer.sampled_views_in_submission.is_empty());
        assert!(renderer.texture_set(views).unwrap() == set);
        assert!(renderer.sampled_views_in_submission.contains(&handle));
    }

    #[test]
    fn set_reuse_requires_the_same_shaders_submission_epoch_and_active_words() {
        let mut last = previous();
        last.fetches[1].binding.constant = 7;
        let mut r = Registers::default();
        assert!(last.matches(((1, 2), [0; 2]), last.stamp, &r));
        assert!(!last.matches(((2, 1), [0; 2]), last.stamp, &r));
        let mut stamp = last.stamp;
        stamp.submission += 1;
        assert!(!last.matches(((1, 2), [0; 2]), stamp, &r));
        stamp = last.stamp;
        stamp.stamp.epoch = None;
        assert!(!last.matches(((1, 2), [0; 2]), stamp, &r));
        r.set(reg::FETCH_CONSTANTS + 6 * 6 + 5, 1);
        assert!(last.matches(((1, 2), [0; 2]), last.stamp, &r));
        r.set(reg::FETCH_CONSTANTS + 6 * 7 + 5, 1);
        assert!(!last.matches(((1, 2), [0; 2]), last.stamp, &r));
    }

    #[test]
    fn only_memory_textures_can_reuse_a_set_across_resolve_writes() {
        let mut last = previous();
        let mut stamp = last.stamp;
        stamp.stamp.resolved_writes += 1;
        let r = Registers::default();
        assert!(!last.matches(((1, 2), [0; 2]), stamp, &r));
        last.memory_only = true;
        assert!(last.matches(((1, 2), [0; 2]), stamp, &r));
        stamp.stamp.resolve_coverage_generation += 1;
        assert!(!last.matches(((1, 2), [0; 2]), stamp, &r));
    }

    #[test]
    fn texture_slots_require_tracked_memory_and_matching_resolve_state() {
        let slot = |memory_only| {
            Some(SlotTexture {
                words: [0; 6],
                sampler: Default::default(),
                texture: DrawTexture {
                    binding: Default::default(),
                    reuse: if memory_only {
                        TextureReuse::MemoryOnly
                    } else {
                        TextureReuse::FullStamp
                    },
                },
            })
        };
        let mut stamp = DrawTextureStamp::default();
        let retained = |old: DrawTextureStamp, current| {
            let mut slots = [slot(true), slot(false)];
            old.retain_slots(&current, &mut slots);
            slots.map(|s| s.is_some())
        };
        assert_eq!(retained(stamp, stamp), [false, false]);
        stamp.stamp.epoch = Some(1);
        assert_eq!(retained(stamp, stamp), [true, true]);
        let mut next = stamp;
        next.stamp.resolved_writes += 1;
        assert_eq!(retained(stamp, next), [true, false]);
        next.stamp.epoch = Some(2);
        assert_eq!(retained(stamp, next), [false, false]);
    }
}
