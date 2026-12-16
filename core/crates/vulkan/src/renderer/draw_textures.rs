// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Texture descriptors for a draw, from the translated shader bindings and SQ fetch registers.
//! A hit reuses the complete descriptor set. Only a miss needs mutable slot lookup and
//! sampled-view tracking. Cache stamps always describe the state before those lookups.

use super::*;
use crate::recorder::DrawTextures;

type TextureViews = [(vk::ImageView, vk::Sampler); TEXTURE_SLOTS as usize];

pub(super) struct LastTextures {
    shaders: (u64, u64),
    stamp: DrawTextureStamp,
    memory_only: bool,
    fetch_words: [[u32; 6]; DRAW_TEXTURE_WORDS],
    set: DrawTextures,
}

impl LastTextures {
    fn matches(&self, shaders: (u64, u64), stamp: DrawTextureStamp, words: &[[u32; 6]]) -> bool {
        stamp.has_epoch()
            && self.shaders == shaders
            && (self.stamp == stamp || (self.memory_only && self.stamp.matches_for_memory(&stamp)))
            && self.fetch_words[..words.len()] == *words
    }
}

impl VulkanRenderer {
    pub(super) fn bind_draw_textures(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        key: &PipelineKey,
        target_key: TargetKey,
        empty_scissor: bool,
        exporting: bool,
    ) -> Result<Option<DrawTextures>, String> {
        let bindings = |shader| {
            self.shaders[&shader]
                .as_ref()
                .expect("ok")
                .translated
                .texture_bindings
                .as_slice()
        };
        let textures = bindings(key.pixel);
        let vertex_textures = bindings(key.vertex);
        let mut fetch_words = [[0; 6]; DRAW_TEXTURE_WORDS];
        let count = textures.len() + vertex_textures.len();
        let registers = bus.registers();
        for (index, texture) in textures.iter().chain(vertex_textures).enumerate() {
            let base = reg::FETCH_CONSTANTS + 6 * texture.constant;
            fetch_words[index].copy_from_slice(registers.range(base, 6));
        }
        let pixel_words = &fetch_words[..textures.len()];
        if self.log_left > 0 {
            self.log_left -= 1;
            self.log.push(self.describe_textures(
                registers,
                draw,
                key,
                target_key,
                textures,
                pixel_words,
            ));
        }
        if let Some(skip) = &debug().skip_texture {
            let skip = u32::from_str_radix(skip, 16).unwrap_or(0);
            if pixel_words
                .iter()
                .any(|words| frey_gpu::bus::physical_address(words[1] & !0xFFF) == skip)
            {
                return Ok(None);
            }
        }

        let shaders = (key.vertex, key.pixel);
        let stamp = DrawTextureStamp {
            stamp: self.texture_stamp(bus),
            submission: self.submissions,
        };
        let cached = self.previous_draw_textures.as_ref().filter(|last| {
            DRAW_TEXTURE_MEMO.with(|on| *on) && last.matches(shaders, stamp, &fetch_words[..count])
        });
        let previous = cached.map(|last| last.set);
        let mut views = [(vk::ImageView::null(), vk::Sampler::null()); TEXTURE_SLOTS as usize];
        let mut memory_only = true;
        if previous.is_some() {
            self.draw_textures_reused += 1;
        } else {
            // Lookup may mutate shader maps. Copy the active bindings only on a miss.
            let mut list = [TextureBinding::default(); DRAW_TEXTURE_WORDS];
            let pixel_count = textures.len();
            list[..pixel_count].copy_from_slice(textures);
            list[pixel_count..count].copy_from_slice(vertex_textures);
            memory_only = self.lookup_texture_slots(
                bus,
                draw,
                stamp,
                list[..count].split_at(pixel_count),
                &fetch_words[..count],
                &mut views,
            )?;
        }
        // Empty scissors left for exports or debugging must still perform texture lookups.
        if empty_scissor {
            self.note_empty_scissor(bus.registers(), draw, exporting);
            return Ok(None);
        }
        if let Some(set) = previous {
            return Ok(Some(set));
        }

        self.note_sampled_views(&views);
        let set = self.texture_set(views)?;
        // A lookup can create a resolved cube, so check eligibility after all lookups.
        let plain = fetch_words[..count]
            .iter()
            .all(|words| self.texture_memoizable(words));
        self.previous_draw_textures = plain.then_some(LastTextures {
            shaders,
            stamp,
            memory_only,
            fetch_words,
            set,
        });
        Ok(Some(set))
    }

    fn texture_set(&mut self, mut views: TextureViews) -> Result<DrawTextures, String> {
        for binding in &mut views {
            if binding.0 == vk::ImageView::null() {
                *binding = (self.blank.view, self.sampler);
            }
        }
        if self.context.device.push_descriptor.is_some() {
            return Ok(DrawTextures::Push(views));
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
        (pixel, vertex): (&[TextureBinding], &[TextureBinding]),
        fetch_words: &[[u32; 6]],
        views: &mut TextureViews,
    ) -> Result<bool, String> {
        let mut all_memory_only = true;
        // Slot by slot: memory-only textures stay valid across resolve writes/layout
        // transitions within the submission (`DrawTextureStamp::matches_for_memory`).
        let full_holds = texture_stamp.has_epoch() && self.slot_textures_stamp == texture_stamp;
        let memory_holds = texture_stamp.has_epoch()
            && self.slot_textures_stamp.matches_for_memory(&texture_stamp);
        if !memory_holds {
            self.slot_textures = [None; TEXTURE_SLOTS as usize];
        } else if !full_holds {
            for slot in &mut self.slot_textures {
                if slot.is_some_and(|kept| !kept.memory_only) {
                    *slot = None;
                }
            }
        }
        // Legacy pixel bindings can extend into the vertex slots. Keep both fetches
        // in the key and let the vertex binding take precedence, in that order.
        let ps = pixel.iter().enumerate().map(|(i, t)| (i, t, "PS"));
        let vs = vertex
            .iter()
            .enumerate()
            .map(|(i, t)| (shader::VERTEX_TEXTURE_FIRST as usize + i, t, "VS"));
        for ((slot, &texture, stage), &words) in ps.chain(vs).zip(fetch_words) {
            if let Some(kept) = self.slot_textures[slot].filter(|_| memory_holds) {
                if kept.words == words && kept.sampler == texture.sampler {
                    views[slot] = kept.binding;
                    all_memory_only &= kept.memory_only;
                    self.slot_textures_reused += 1;
                    continue;
                }
            }
            let looked_up = self.draw_texture(bus, texture, words, draw, stage)?;
            views[slot] = looked_up.binding;
            all_memory_only &= looked_up.memory_only;
            self.slot_textures[slot] = self.texture_memoizable(&words).then_some(SlotTexture {
                words,
                sampler: texture.sampler,
                binding: looked_up.binding,
                memory_only: looked_up.memory_only,
            });
        }
        self.slot_textures_stamp = texture_stamp;
        Ok(all_memory_only)
    }

    #[cold]
    fn describe_textures(
        &self,
        r: &frey_gpu::registers::Registers,
        draw: &Draw,
        key: &PipelineKey,
        target_key: TargetKey,
        textures: &[TextureBinding],
        fetch_words: &[[u32; 6]],
    ) -> String {
        let described: Vec<String> = textures
            .iter()
            .zip(fetch_words)
            .map(|(texture, words)| {
                let constant = texture.constant;
                let f = FetchConstant::decode(words);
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
            stamp: DrawTextureStamp {
                stamp: TextureStamp {
                    epoch: Some(7),
                    ..Default::default()
                },
                submission: 3,
            },
            memory_only: false,
            fetch_words: [[0; 6]; DRAW_TEXTURE_WORDS],
            set: DrawTextures::Set(vk::DescriptorSet::null()),
        }
    }

    #[test]
    fn set_reuse_requires_the_same_shaders_submission_epoch_and_active_words() {
        let last = previous();
        let mut words = [[0; 6]; DRAW_TEXTURE_WORDS];
        assert!(last.matches((1, 2), last.stamp, &words));
        assert!(!last.matches((2, 1), last.stamp, &words));
        let mut stamp = last.stamp;
        stamp.submission += 1;
        assert!(!last.matches((1, 2), stamp, &words));
        stamp = last.stamp;
        stamp.stamp.epoch = None;
        assert!(!last.matches((1, 2), stamp, &words));
        words[DRAW_TEXTURE_WORDS - 1][5] = 1;
        assert!(!last.matches((1, 2), last.stamp, &words));
        assert!(last.matches((1, 2), last.stamp, &words[..1]));
    }

    #[test]
    fn only_memory_textures_can_reuse_a_set_across_resolve_writes() {
        let mut last = previous();
        let mut stamp = last.stamp;
        stamp.stamp.resolved_writes += 1;
        let words = [[0; 6]];
        assert!(!last.matches((1, 2), stamp, &words));
        last.memory_only = true;
        assert!(last.matches((1, 2), stamp, &words));
        stamp.stamp.resolve_coverage_generation += 1;
        assert!(!last.matches((1, 2), stamp, &words));
    }
}
