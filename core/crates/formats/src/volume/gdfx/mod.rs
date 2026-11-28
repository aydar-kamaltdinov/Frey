// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! GDFX: the file system of Xbox 360 discs (ISO dumps) and of the image inside GOD packages.
//!
//! A directory is a binary search tree of entries stored in consecutive sectors; each entry
//! holds the offsets of its left and right subtrees. We walk the whole tree and sort the result,
//! so listing order does not depend on how the mastering tool balanced it.
//!
//! The same reader serves ISO files (storage = the file, partition found by probing) and SVOD
//! (storage = the reassembled data blocks, partition at 0).

pub mod constants;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use self::constants::*;
use super::{Entry, EntryKind, Volume};
use crate::bytes::Bytes;
use crate::error::{Error, Result};
use crate::path;
use crate::storage::{ReadAt, SubStorage};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Extent {
    sector: u32,
    size: u32,
}

#[derive(Clone, Debug)]
struct Node {
    name: String,
    extent: Extent,
    directory: bool,
}

pub struct GdfxVolume {
    storage: Arc<dyn ReadAt>,
    partition: u64,
    root: Extent,
    directories: Mutex<HashMap<Extent, Arc<Vec<Node>>>>,
}

impl GdfxVolume {
    /// Opens a disc image, probing the known partition offsets.
    pub fn open(storage: Arc<dyn ReadAt>) -> Result<Self> {
        for partition in PARTITION_OFFSETS {
            if let Some(volume) = Self::try_partition(storage.clone(), partition)? {
                return Ok(volume);
            }
        }
        Err(Error::malformed(
            "no GDFX volume descriptor at any known partition offset",
        ))
    }

    /// Opens a GDFX image whose partition starts at `partition` (SVOD: 0).
    pub fn open_at(storage: Arc<dyn ReadAt>, partition: u64) -> Result<Self> {
        Self::try_partition(storage, partition)?
            .ok_or_else(|| Error::malformed(format!("no GDFX volume descriptor at {partition:#x}")))
    }

    /// Byte offset of the game partition inside the image.
    pub fn partition_offset(&self) -> u64 {
        self.partition
    }

    fn try_partition(storage: Arc<dyn ReadAt>, partition: u64) -> Result<Option<Self>> {
        let descriptor_offset = partition + DESCRIPTOR_SECTOR * SECTOR_SIZE;
        if descriptor_offset + SECTOR_SIZE > storage.len() {
            return Ok(None);
        }
        let descriptor = storage.read_vec(descriptor_offset, SECTOR_SIZE as usize)?;
        if !descriptor.starts_with(MAGIC) {
            return Ok(None);
        }
        let bytes = Bytes::new(&descriptor);
        let root = Extent {
            sector: bytes.u32_le(DESCRIPTOR_ROOT_SECTOR)?,
            size: bytes.u32_le(DESCRIPTOR_ROOT_SIZE)?,
        };
        Ok(Some(Self {
            storage,
            partition,
            root,
            directories: Mutex::new(HashMap::new()),
        }))
    }

    fn extent_offset(&self, extent: Extent) -> u64 {
        self.partition + extent.sector as u64 * SECTOR_SIZE
    }

    fn directory(&self, extent: Extent) -> Result<Arc<Vec<Node>>> {
        if let Some(nodes) = self.directories.lock().unwrap().get(&extent) {
            return Ok(nodes.clone());
        }
        let nodes = Arc::new(self.parse_directory(extent)?);
        self.directories
            .lock()
            .unwrap()
            .insert(extent, nodes.clone());
        Ok(nodes)
    }

    fn parse_directory(&self, extent: Extent) -> Result<Vec<Node>> {
        if extent.size == 0 {
            return Ok(Vec::new());
        }
        if extent.size > MAX_DIRECTORY_BYTES {
            return Err(Error::malformed(format!(
                "directory of {:#x} bytes",
                extent.size
            )));
        }
        let raw = self
            .storage
            .read_vec(self.extent_offset(extent), extent.size as usize)?;
        let table = Bytes::new(&raw);
        let mut nodes = Vec::new();
        let mut visited = std::collections::HashSet::new();
        let mut pending = vec![0usize];
        while let Some(offset) = pending.pop() {
            if !visited.insert(offset) {
                continue;
            }
            if nodes.len() >= MAX_DIRECTORY_ENTRIES {
                return Err(Error::malformed("directory has too many entries"));
            }
            let left = table.u16_le(offset + ENTRY_LEFT)?;
            if left == PADDING {
                continue;
            }
            let right = table.u16_le(offset + ENTRY_RIGHT)?;
            let name_length = table.u8(offset + ENTRY_NAME_LENGTH)? as usize;
            let name = table.text(offset + ENTRY_NAME, name_length)?;
            let attributes = table.u8(offset + ENTRY_ATTRIBUTES)?;
            nodes.push(Node {
                name,
                extent: Extent {
                    sector: table.u32_le(offset + ENTRY_SECTOR)?,
                    size: table.u32_le(offset + ENTRY_SIZE)?,
                },
                directory: attributes & ATTRIBUTE_DIRECTORY != 0,
            });
            for child in [left, right] {
                if child != 0 {
                    pending.push(child as usize * SUBTREE_UNIT);
                }
            }
        }
        nodes.sort_by_key(|node| node.name.to_ascii_lowercase());
        Ok(nodes)
    }

    /// Follows `relative` from the root; `None` for the root itself.
    fn resolve(&self, relative: &str) -> Result<Option<Node>> {
        let mut current: Option<Node> = None;
        for component in path::components(relative) {
            let extent = match &current {
                None => self.root,
                Some(node) if node.directory => node.extent,
                Some(_) => return Err(Error::NotFound(relative.to_string())),
            };
            let nodes = self.directory(extent)?;
            let found = nodes
                .iter()
                .find(|node| path::same_name(&node.name, component))
                .cloned()
                .ok_or_else(|| Error::NotFound(relative.to_string()))?;
            current = Some(found);
        }
        Ok(current)
    }
}

impl Volume for GdfxVolume {
    fn read_dir(&self, relative: &str) -> Result<Vec<Entry>> {
        let extent = match self.resolve(relative)? {
            None => self.root,
            Some(node) if node.directory => node.extent,
            Some(_) => return Err(Error::NotFound(relative.to_string())),
        };
        Ok(self
            .directory(extent)?
            .iter()
            .map(|node| Entry {
                name: node.name.clone(),
                kind: if node.directory {
                    EntryKind::Directory
                } else {
                    EntryKind::File
                },
                size: if node.directory {
                    0
                } else {
                    node.extent.size as u64
                },
            })
            .collect())
    }

    fn open(&self, relative: &str) -> Result<Arc<dyn ReadAt>> {
        match self.resolve(relative)? {
            Some(node) if !node.directory => Ok(Arc::new(SubStorage::new(
                self.storage.clone(),
                self.extent_offset(node.extent),
                node.extent.size as u64,
            )?)),
            _ => Err(Error::NotFound(relative.to_string())),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::storage::MemoryStorage;

    /// One directory entry for a synthetic image: (name, sector, size, is directory).
    pub type TestEntry<'a> = (&'a str, u32, u32, bool);

    /// Encodes entries as a right-leaning chain, the simplest valid tree.
    pub fn directory_bytes(entries: &[TestEntry]) -> Vec<u8> {
        let mut out = Vec::new();
        for (index, (name, sector, size, directory)) in entries.iter().enumerate() {
            let start = out.len();
            let length = (ENTRY_NAME + name.len()).next_multiple_of(ENTRY_ALIGNMENT);
            let right = if index + 1 < entries.len() {
                ((start + length) / SUBTREE_UNIT) as u16
            } else {
                0
            };
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&right.to_le_bytes());
            out.extend_from_slice(&sector.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
            out.push(if *directory { ATTRIBUTE_DIRECTORY } else { 0 });
            out.push(name.len() as u8);
            out.extend_from_slice(name.as_bytes());
            out.resize(start + length, 0);
        }
        out
    }

    /// A tiny image: root {default.xex, NFS/ {ZDIR.BIN}} with a partition at `partition`.
    pub fn sample_image(partition: u64) -> Vec<u8> {
        let sector = SECTOR_SIZE as usize;
        let base = partition as usize;
        let mut image = vec![0u8; base + 40 * sector];
        let put = |image: &mut Vec<u8>, at: usize, bytes: &[u8]| {
            image[base + at..base + at + bytes.len()].copy_from_slice(bytes)
        };
        let mut descriptor = MAGIC.to_vec();
        descriptor.extend_from_slice(&33u32.to_le_bytes());
        descriptor.extend_from_slice(&(sector as u32).to_le_bytes());
        put(&mut image, 32 * sector, &descriptor);
        let root = directory_bytes(&[("default.xex", 35, 4, false), ("NFS", 34, 0x800, true)]);
        put(&mut image, 33 * sector, &root);
        put(
            &mut image,
            34 * sector,
            &directory_bytes(&[("ZDIR.BIN", 36, 3, false)]),
        );
        put(&mut image, 35 * sector, b"XEX2");
        put(&mut image, 36 * sector, b"dir");
        image
    }

    #[test]
    fn finds_the_xgd2_partition() {
        let storage = Arc::new(MemoryStorage::new(sample_image(0xFD9_0000)));
        let volume = GdfxVolume::open(storage).unwrap();
        assert_eq!(volume.partition_offset(), 0xFD9_0000);
        assert_eq!(
            volume.open("DEFAULT.XEX").unwrap().read_vec(0, 4).unwrap(),
            b"XEX2"
        );
    }

    #[test]
    fn lists_directories_sorted_and_opens_nested_files() {
        let volume = GdfxVolume::open(Arc::new(MemoryStorage::new(sample_image(0)))).unwrap();
        let names: Vec<_> = volume
            .read_dir("")
            .unwrap()
            .into_iter()
            .map(|entry| entry.name)
            .collect();
        assert_eq!(names, ["default.xex", "NFS"]);
        assert_eq!(
            volume.open("nfs/zdir.bin").unwrap().read_vec(0, 3).unwrap(),
            b"dir"
        );
        assert!(matches!(volume.open("NFS"), Err(Error::NotFound(_))));
    }

    #[test]
    fn rejects_images_without_a_descriptor() {
        let storage = Arc::new(MemoryStorage::new(vec![0u8; 0x20000]));
        assert!(GdfxVolume::open(storage).is_err());
    }
}
