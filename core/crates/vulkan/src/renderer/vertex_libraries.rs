// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! One Vulkan vertex library per distinct translated vertex module. Guest shaders keep
//! their own keys, upload and export metadata; only the library (the driver compile) is
//! shared, and only after the translated words are equal in full.
use frey_gpu::fast_hash::FastMap;

#[derive(Default)]
pub(super) struct VertexLibraries {
    /// Keys of the modules seen so far, by (word count, tessellated)
    by_size: FastMap<(usize, bool), Vec<u64>>,
}

impl VertexLibraries {
    /// The key whose library `key` uses: an earlier key with the same words and
    /// tessellation, or `key` itself (remembered for later modules)
    pub(super) fn intern<'a>(
        &mut self,
        key: u64,
        words: &[u32],
        tessellated: bool,
        lookup: impl Fn(u64) -> Option<&'a [u32]>,
    ) -> u64 {
        let candidates = self.by_size.entry((words.len(), tessellated)).or_default();
        if let Some(&previous) = candidates
            .iter()
            .find(|&&previous| lookup(previous) == Some(words))
        {
            return previous;
        }
        candidates.push(key);
        key
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identical_size_is_insufficient_and_tessellation_uses_its_own_stages() {
        let mut libraries = VertexLibraries::default();
        let modules = [vec![10, 20], vec![10, 21], vec![10, 20], vec![10, 20]];
        for (index, expected) in [0, 1, 0, 3].into_iter().enumerate() {
            let words = &modules[index];
            let key = libraries.intern(index as u64, words, index == 3, |k| {
                Some(modules[k as usize].as_slice())
            });
            assert_eq!(key, expected);
        }
    }
}
