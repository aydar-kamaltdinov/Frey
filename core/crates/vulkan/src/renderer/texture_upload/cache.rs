// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! A guest image is identified by its fetch layout and mip selection. Validate the
//! stored byte count, base and mip watches before returning the same entry's view.

use super::*;
use crate::texture_cache_log::Key;

fn texture_key(words: &[u32; 6], address: u32, mip_key: u32) -> Key {
    let swizzle = (words[3] >> 1) & 0xFFF;
    // A 1x1 2D and a 1x1x1 3D image can share an address but need different views.
    let dimension = (words[5] >> 9) & 3;
    let layout = [
        texture_key_word0(words[0]),
        words[1] & !0x0F00,
        words[2],
        mip_key,
    ];
    (address, swizzle | (dimension << 12), layout)
}

impl VulkanRenderer {
    pub(super) fn lookup_guest_texture(
        &mut self,
        bus: &mut dyn GpuBus,
        words: &[u32; 6],
        address: u32,
        bytes: u32,
        mip_key: u32,
    ) -> GuestTexture {
        let key = texture_key(words, address, mip_key);
        self.refresh_resolve_ranges();
        let reason = match self.textures.get_mut(&key) {
            None => UploadReason::Missing,
            Some(texture) if texture.bytes != bytes => UploadReason::SizeChanged,
            Some(texture) => {
                if !texture.is_dirty(
                    bus,
                    address,
                    self.frames,
                    self.submissions,
                    &self.texture_flushes,
                    &mut self.source_scratch,
                ) {
                    let view = SampledView::of(&texture.image);
                    let kind = texture.memo_kind(words, address, self.frames, &self.resolve_ranges);
                    return GuestTexture::Cached((view, kind));
                }
                UploadReason::MemoryWritten
            }
        };
        GuestTexture::Upload(GuestUpload { key, reason })
    }
}

/// A GPU-owned range must be materialized before it can be read again.
fn range_dirty(bus: &mut dyn GpuBus, address: u32, bytes: u32, known: Option<u32>) -> bool {
    if bus.has_gpu_read(address, bytes) {
        return true;
    }
    match bus.range_version(address, bytes) {
        Some(version) => known != Some(version),
        None => bus.take_dirty(address, bytes),
    }
}

impl Texture {
    fn is_dirty(
        &mut self,
        bus: &mut dyn GpuBus,
        address: u32,
        frame: u64,
        submission: u64,
        flushes: &TextureFlushes,
        scratch: &mut Vec<u8>,
    ) -> bool {
        let base_dirty = if let Some(base) = &mut self.sparse_base {
            base.is_dirty(bus, flushes, scratch)
        } else if self.volatility.is_polled(frame) {
            self.polled_dirty(bus, address, submission)
        } else {
            let changed = range_dirty(bus, address, self.bytes, self.version);
            if changed
                && self.mips.is_none()
                && self.sparse_mips.is_none()
                && bus.range_version(address, self.bytes).is_some()
                && bus.physical_bytes(address, self.bytes as usize).is_some()
            {
                self.volatility.note_write(frame);
            }
            changed
        };
        base_dirty
            || self
                .mips
                .is_some_and(|(address, bytes, version)| range_dirty(bus, address, bytes, version))
            || self
                .sparse_mips
                .as_mut()
                .is_some_and(|tail| tail.is_dirty(bus, flushes, scratch))
    }
}

#[cfg(test)]
mod tests {
    use super::{PolledHash, TextureVolatility};

    #[test]
    fn submission_and_hash_zero_only_match_after_a_successful_copy() {
        let mut history = TextureVolatility::default();
        let first = PolledHash {
            submission: 0,
            hash: 0,
            version: None,
        };
        assert!(!history.checked_in(0));
        assert!(history.needs_copy(first));
        assert!(!history.checked_in(0));
        history.copied(false);
        assert!(history.checked_in(0));
        let next = PolledHash {
            submission: 1,
            hash: 0,
            version: None,
        };
        assert!(!history.checked_in(1));
        assert!(!history.needs_copy(next));
        assert!(history.checked_in(1));
        // The next upload was versioned. Its image has no committed hash.
        history.copied(false);
        assert!(!history.checked_in(1));
        assert!(history.needs_copy(next));
    }

    #[test]
    fn protected_uploads_keep_watches_until_ordinary_rewrites_resume() {
        let mut history = TextureVolatility::default();
        for frame in 1..=10 {
            history.note_write(frame);
            assert!(!history.is_polled(frame));
            history.copied(true);
        }
        for frame in 11..=14 {
            history.note_write(frame);
            history.copied(false);
            assert_eq!(history.is_polled(frame), frame == 14);
        }
    }
}
