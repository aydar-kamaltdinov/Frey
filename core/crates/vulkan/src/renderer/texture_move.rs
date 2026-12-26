// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Carry a cached image along with a move of its complete guest storage. Only the
//! cache key changes. Draws already using the image keep their original views.

use frey_gpu::bus::GpuBus;

use super::{Texture, VulkanRenderer};
use crate::memory_copy::MemoryCopy;
use crate::sparse_texture::SparseWatch;
use crate::texture_cache_log::Key;

const ADDRESS: u32 = !0xfff;

pub(super) struct TextureMove {
    old: Key,
    new: Key,
    mip: Option<(u32, u32)>,
}

fn moved_key(key: Key, bytes: u32, mip: Option<(u32, u32)>, copy: MemoryCopy) -> Option<Key> {
    let (base, view, mut layout) = key;
    if base != copy.source
        || layout[1] & ADDRESS != base
        || bytes > copy.bytes
        || copy.destination & !ADDRESS != 0
        || base == copy.destination
    {
        return None;
    }
    let chain = layout[3] & ADDRESS;
    if let Some((address, length)) = mip {
        let offset = address.checked_sub(base)?;
        if chain != address || offset.checked_add(length)? > copy.bytes {
            return None;
        }
        layout[3] = (copy.destination + offset) | (layout[3] & !ADDRESS);
    } else if chain != 0 {
        return None;
    }
    layout[1] = copy.destination | (layout[1] & !ADDRESS);
    Some((copy.destination, view, layout))
}

impl Texture {
    fn current_for_move(&self, bus: &dyn GpuBus, base: u32, frame: u64) -> bool {
        let current = |address, bytes, version: Option<u32>| {
            version.is_some() && version == bus.tracked_range_version(address, bytes)
        };
        self.sparse_base.is_none()
            && self.sparse_mips.as_ref().is_none_or(|tail| {
                matches!(tail.watch, SparseWatch::Watched(v) if current(tail.address, tail.bytes, v))
            })
            && !self.is_polled(frame)
            && current(base, self.bytes, self.version)
            && self.mips.is_none_or(|(a, n, v)| current(a, n, v))
    }
}

impl VulkanRenderer {
    pub(super) fn prepare_texture_move(
        &self,
        bus: &mut dyn GpuBus,
        copy: MemoryCopy,
    ) -> Option<TextureMove> {
        let (&old, texture) = self.textures.iter().find(|(k, _)| k.0 == copy.source)?;
        let mip = texture.mip_span().map(|(start, end)| (start, end - start));
        let new = moved_key(old, texture.bytes, mip, copy)?;
        if self.textures.contains_key(&new)
            || bus.has_gpu_read(copy.source, copy.bytes)
            || bus.has_gpu_read(copy.destination, copy.bytes)
            || !texture.current_for_move(bus, old.0, self.frames)
        {
            return None;
        }
        // Arm before the copy. A CPU store drops its watch, including in the overlap.
        bus.watch_for_textures(new.0, texture.bytes);
        if let Some((_, n)) = mip {
            bus.watch_for_textures(new.2[3] & ADDRESS, n);
        }
        texture
            .current_for_move(bus, old.0, self.frames)
            .then_some(TextureMove { old, new, mip })
    }

    pub(super) fn finish_texture_move(
        &mut self,
        bus: &dyn GpuBus,
        moved: TextureMove,
    ) -> Option<()> {
        let TextureMove { old, new, mip } = moved;
        let texture = self.textures.get(&old)?;
        // Both watches must survive. Reading versions and rearming here could hide
        // a racing store. Only the destination's new versions describe the image.
        let versions = |from, to, n| {
            bus.tracked_range_version(from, n)?;
            bus.tracked_range_version(to, n)
        };
        let version = versions(old.0, new.0, texture.bytes)?;
        // Track the complete relocated chain as one range. A later write
        // rebuilds the usual dense and sparse watches on upload.
        let mips = if let Some((a, n)) = mip {
            let to = new.2[3] & ADDRESS;
            let v = versions(a, to, n)?;
            self.record_cached_texture_range(to, n);
            Some((to, n, Some(v)))
        } else {
            None
        };
        let mut texture = self.textures.remove(&old)?;
        self.record_cached_texture_range(new.0, texture.bytes);
        texture.version = Some(version);
        texture.mips = mips;
        texture.sparse_mips = None;
        texture.volatility = Default::default();
        self.textures.insert(new, texture);
        self.texture_generation += 1;
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COPY: MemoryCopy = MemoryCopy {
        source: 0x4000,
        destination: 0x3000,
        bytes: 0x3000,
    };
    const BASE: Key = (0x4000, 7, [1, 0x4054, 3, 0x10]);
    const CHAIN: Key = (0x4000, 7, [1, 0x4054, 3, 0x6030]);

    #[test]
    #[ignore = "requires an available headless Vulkan device"]
    fn a_moved_image_follows_the_new_address_and_its_writes() {
        use super::super::{FETCH_TYPE_TEXTURE, FORMAT_8_8_8_8, TEXTURE_DIMENSION_2D};
        let mut renderer = VulkanRenderer::new().unwrap();
        let mut bus = frey_gpu::replay::ReplayBus::default();
        let words = |base| {
            [
                FETCH_TYPE_TEXTURE,
                base | FORMAT_8_8_8_8,
                31,
                0,
                0,
                TEXTURE_DIMENSION_2D << 9,
            ]
        };
        let data = [42; 128];
        bus.write_bytes(COPY.source, &data);
        let first = renderer
            .texture_words(&mut bus, words(COPY.source))
            .unwrap();
        let moved = renderer.prepare_texture_move(&mut bus, COPY).unwrap();
        bus.write_bytes(COPY.destination, &data);
        renderer.finish_texture_move(&bus, moved).unwrap();
        let next = renderer
            .texture_words(&mut bus, words(COPY.destination))
            .unwrap();
        assert_eq!(first.handle, next.handle);
        let back = MemoryCopy {
            source: COPY.destination,
            destination: COPY.source,
            ..COPY
        };
        assert!(renderer.prepare_texture_move(&mut bus, back).is_some());
        bus.write_bytes(COPY.destination, &[77]);
        assert!(renderer.prepare_texture_move(&mut bus, back).is_none());
        renderer.finish().unwrap();
    }

    #[test]
    fn moves_the_base_and_chain_without_changing_their_format_or_level_bits() {
        assert_eq!(
            moved_key(BASE, 0x2000, None, COPY),
            Some((0x3000, 7, [1, 0x3054, 3, 0x10]))
        );
        assert_eq!(
            moved_key(CHAIN, 0x2000, Some((0x6000, 0x1000)), COPY),
            Some((0x3000, 7, [1, 0x3054, 3, 0x5030]))
        );
    }

    #[test]
    fn keeps_the_old_key_for_partial_or_separately_stored_levels() {
        assert!(moved_key(BASE, 0x3001, None, COPY).is_none());
        for mip in [None, Some((0x6000, 0x1001)), Some((0x2000, 0x1000))] {
            assert!(moved_key(CHAIN, 0x2000, mip, COPY).is_none());
        }
    }
}
