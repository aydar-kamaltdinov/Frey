// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! What the texture cache takes in and lets go (`renderer` `textures`), for the report: every
//! entry made, every one replaced under its own key (and why), and the same guest memory kept
//! under another key (one texture stored twice: the cache grows and uploads repeat). The cache
//! evicts nothing by itself: an entry goes only when its key is made again.
//!
//! `FREY_LOG_TEXTURES=1` prints every event as it happens; the report always has the counts
//! and the first cases.

use frey_gpu::fast_hash::FastMap;

/// Cases of the same memory under another key listed in the report
const LISTED_ALIASES: usize = 24;
/// Entries uploaded again listed in the report
const LISTED_REWRITES: usize = 16;

/// The cache key (`renderer` `textures`): address, swizzle | dimension << 12,
/// [fetch words 0-2, mip key (mip_address | levels << 4 | packed_tail)]
pub type Key = (u32, u32, [u32; 4]);

/// Why an entry under the same key was replaced (`renderer` upload reason 1; reason 2,
/// memory written, uploads into the same image: `rewritten`)
#[derive(Clone, Copy)]
pub enum Replaced {
    /// The fetch constant's size or format changed, or the image no longer fits it
    Changed,
}

#[derive(Default)]
pub struct TextureCacheLog {
    made: u64,
    replaced_changed: u64,
    replaced_rewritten: u64,
    /// Per entry uploaded again: times, its bytes
    rewrites: FastMap<Key, (u64, u32)>,
    /// Entries and their guest bytes held now
    held: u64,
    held_bytes: u64,
    /// The first key seen for each piece of memory: (address, format, size words) → key
    memory: FastMap<(u32, u32, u32), Key>,
    /// Entries made for memory another key already holds, and their bytes
    aliases: u64,
    alias_bytes: u64,
    /// The bits the keys differed in, ORed over all cases: [swizzle, word 0, word 1, word 2, mip]
    alias_bits: [u32; 5],
    alias_cases: Vec<String>,
    /// The first key seen for each content: (bytes hash, format, size words) → key
    contents: FastMap<(u64, u32, u32), Key>,
    /// Entries made for content another address already holds, and their bytes
    copies: u64,
    copy_bytes: u64,
    copy_cases: Vec<String>,
}

fn every_event() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FREY_LOG_TEXTURES").is_ok_and(|value| value == "1"))
}

/// The memory a key reads: address, format (word 1 bits 0-5), size (word 2)
fn memory_of(key: &Key) -> (u32, u32, u32) {
    (key.0, key.2[1] & 0x3F, key.2[2])
}

impl TextureCacheLog {
    /// A new entry under `key` (`replaced`: one under the same key was dropped for it)
    /// The same data (`content`: a hash of the guest bytes) under another address: one image
    /// kept twice
    fn note_content(&mut self, key: Key, bytes: u32, content: u64) {
        let index = (content, key.2[1] & 0x3F, key.2[2]);
        match self.contents.get(&index).copied() {
            Some(first) if first.0 != key.0 => {
                self.copies += 1;
                self.copy_bytes += bytes as u64;
                let line = format!(
                    "{:08X} holds the same {bytes} bytes as {:08X} (format {}, size {:08X})",
                    key.0, first.0, index.1, index.2
                );
                if every_event() {
                    eprintln!("texture cache: same data at another address: {line}");
                }
                if self.copy_cases.len() < LISTED_ALIASES {
                    self.copy_cases.push(line);
                }
            }
            Some(_) => {}
            None => {
                self.contents.insert(index, key);
            }
        }
    }

    pub fn put(
        &mut self,
        key: Key,
        bytes: u32,
        replaced: Option<(Replaced, u32)>,
        content: Option<u64>,
    ) {
        if let Some(content) = content {
            self.note_content(key, bytes, content);
        }
        match replaced {
            Some((reason, old_bytes)) => {
                match reason {
                    Replaced::Changed => self.replaced_changed += 1,
                }
                self.held_bytes = self.held_bytes.saturating_sub(old_bytes as u64);
                if every_event() {
                    let why = match reason {
                        Replaced::Changed => "size or format changed",
                    };
                    eprintln!("texture cache: replaced {key:08X?} ({why}), {bytes} bytes");
                }
            }
            None => {
                self.made += 1;
                self.held += 1;
                if every_event() {
                    eprintln!("texture cache: put {key:08X?}, {bytes} bytes");
                }
            }
        }
        self.held_bytes += bytes as u64;
        let memory = memory_of(&key);
        match self.memory.get(&memory).copied() {
            Some(first) if first != key && replaced.is_none() => self.note_alias(first, key, bytes),
            Some(_) => {}
            None => {
                self.memory.insert(memory, key);
            }
        }
    }

    /// The entry under `key` uploaded again in place: the guest wrote its memory
    /// The entry under `key` is uploaded again: its memory was written
    pub fn rewritten(&mut self, key: Key, bytes: u32) {
        self.replaced_rewritten += 1;
        let entry = self.rewrites.entry(key).or_insert((0, bytes));
        entry.0 += 1;
        if every_event() {
            eprintln!("texture cache: uploaded again {key:08X?} (memory written), {bytes} bytes");
        }
    }

    fn note_alias(&mut self, first: Key, key: Key, bytes: u32) {
        self.aliases += 1;
        self.alias_bytes += bytes as u64;
        let differ = [
            first.1 ^ key.1,
            first.2[0] ^ key.2[0],
            first.2[1] ^ key.2[1],
            first.2[2] ^ key.2[2],
            first.2[3] ^ key.2[3],
        ];
        for (all, bits) in self.alias_bits.iter_mut().zip(differ) {
            *all |= bits;
        }
        let line = format!(
            "{:08X}: {first:08X?} and {key:08X?} differ in swizzle {:03X}, words {:08X} {:08X} {:08X}, mip {:08X}, {bytes} bytes again",
            key.0, differ[0], differ[1], differ[2], differ[3], differ[4]
        );
        if every_event() {
            eprintln!("texture cache: same memory under another key: {line}");
        }
        if self.alias_cases.len() < LISTED_ALIASES {
            self.alias_cases.push(line);
        }
    }

    pub fn report(&self) -> String {
        let mut text = format!(
            "\n  texture cache: {} entries held ({} MiB of guest memory), {} made, replaced under their own key {} (size or format changed), uploaded again in place {} (memory written), never evicted otherwise",
            self.held,
            self.held_bytes >> 20,
            self.made,
            self.replaced_changed,
            self.replaced_rewritten
        );
        let mut rewrites: Vec<_> = self.rewrites.iter().collect();
        rewrites.sort_by_key(|(_, entry)| std::cmp::Reverse(entry.0 * entry.1 as u64));
        text += &format!(
            "\n  textures uploaded again: {} entries; most bytes uploaded (address, format word, bytes: times):",
            rewrites.len()
        );
        for (key, (times, bytes)) in rewrites.iter().take(LISTED_REWRITES) {
            text += &format!("\n    {:08X} {:08X} {bytes}: {times}", key.0, key.2[0]);
        }
        text += &format!(
            "\n  texture cache, same memory (address, format, size) under another key: {} entries, {} MiB; keys differed in swizzle {:03X}, words {:08X} {:08X} {:08X}, mip {:08X}",
            self.aliases,
            self.alias_bytes >> 20,
            self.alias_bits[0],
            self.alias_bits[1],
            self.alias_bits[2],
            self.alias_bits[3],
            self.alias_bits[4]
        );
        for line in &self.alias_cases {
            text += &format!("\n    {line}");
        }
        text += &format!(
            "\n  texture cache, the same data (bytes, format, size) at another address: {} entries, {} MiB",
            self.copies,
            self.copy_bytes >> 20
        );
        for line in &self.copy_cases {
            text += &format!("\n    {line}");
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_memory_under_another_key_is_counted_with_the_bits_that_differ() {
        let mut log = TextureCacheLog::default();
        let a: Key = (0x1000, 0x688, [0x0000_0002, 0x0000_1006, 0x00FF_00FF, 0x10]);
        let b: Key = (0x1000, 0x688, [0x0000_0402, 0x0000_1006, 0x00FF_00FF, 0x10]);
        log.put(a, 4096, None, Some(7));
        log.rewritten(a, 4096);
        log.put(a, 4096, Some((Replaced::Changed, 4096)), Some(7));
        log.put(b, 4096, None, Some(8));
        let c: Key = (0x9000, 0x688, [0x0000_0002, 0x0000_1006, 0x00FF_00FF, 0x10]);
        log.put(c, 4096, None, Some(7));
        assert_eq!(log.copies, 1);
        // a, b and c made; a replaced once and uploaded again once; b the same memory as a
        assert_eq!(
            (
                log.made,
                log.replaced_rewritten,
                log.replaced_changed,
                log.aliases
            ),
            (3, 1, 1, 1)
        );
        assert_eq!(log.alias_bits[1], 0x400);
        assert_eq!(log.held_bytes, 12288);
    }
}
