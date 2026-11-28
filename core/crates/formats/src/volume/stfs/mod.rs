// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! STFS: the file system inside CON/LIVE/PIRS packages (XBLA games, title updates, DLC).
//!
//! Data blocks of 4 KiB are interleaved with hash tables: one level-0 table per 0xAA blocks,
//! one level-1 table per 0x70E4 blocks, one level-2 table above that. A table has one or two
//! copies depending on the package type. A block's position in the file therefore depends only on
//! its number ("backing block number" below), and a file whose blocks are not consecutive is
//! followed through the "next block" field of each block's hash entry.
//!
//! Limitation: for two-copy packages we always read the first copy of a hash table; choosing the
//! active copy needs the status bits of the parent table. No such sample is checked yet.

pub mod constants;

use std::sync::Arc;

use self::constants::*;
use super::{Entry, EntryKind, Volume};
use crate::bytes::Bytes;
use crate::error::{Error, Result};
use crate::path;
use crate::storage::{check_range, ReadAt};

/// The STFS fields of an XContent volume descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StfsDescriptor {
    pub block_separation: u8,
    pub file_table_blocks: u16,
    pub file_table_first_block: u32,
    pub allocated_blocks: u32,
}

/// Block number → byte offset arithmetic of one package.
#[derive(Clone, Copy, Debug)]
struct Layout {
    /// Offset of backing block 0: the header rounded up to a block
    first_block_offset: u64,
    /// 0 for one table copy, 1 for two
    copies_shift: u32,
}

impl Layout {
    fn new(header_size: u32, descriptor: &StfsDescriptor) -> Self {
        let first_block_offset = (header_size as u64).next_multiple_of(BLOCK_SIZE);
        let single = descriptor.block_separation & SEPARATION_SINGLE_TABLE_COPY != 0;
        Self {
            first_block_offset,
            copies_shift: if single { 0 } else { 1 },
        }
    }

    /// Backing position of data block `block`, counting the hash tables placed before it.
    fn data_backing(&self, block: u64) -> u64 {
        let shift = self.copies_shift;
        let backing = (((block + BLOCKS_PER_HASH_TABLE) / BLOCKS_PER_HASH_TABLE) << shift) + block;
        if block < BLOCKS_PER_HASH_TABLE {
            backing
        } else if block < BLOCKS_PER_LEVEL1_TABLE {
            backing + (((block + BLOCKS_PER_LEVEL1_TABLE) / BLOCKS_PER_LEVEL1_TABLE) << shift)
        } else {
            (1 << shift)
                + backing
                + (((block + BLOCKS_PER_LEVEL1_TABLE) / BLOCKS_PER_LEVEL1_TABLE) << shift)
        }
    }

    /// Backing position of the level-0 hash table that covers data block `block`.
    fn level0_backing(&self, block: u64) -> u64 {
        if block < BLOCKS_PER_HASH_TABLE {
            return 0;
        }
        let step = if self.copies_shift == 0 {
            LEVEL0_STEP_SINGLE_COPY
        } else {
            LEVEL0_STEP_TWO_COPIES
        };
        let mut backing = (block / BLOCKS_PER_HASH_TABLE) * step;
        backing += ((block / BLOCKS_PER_LEVEL1_TABLE) + 1) << self.copies_shift;
        if block / BLOCKS_PER_LEVEL1_TABLE == 0 {
            backing
        } else {
            backing + (1 << self.copies_shift)
        }
    }

    fn data_offset(&self, block: u64) -> u64 {
        self.first_block_offset + self.data_backing(block) * BLOCK_SIZE
    }

    fn hash_entry_offset(&self, block: u64) -> u64 {
        self.first_block_offset
            + self.level0_backing(block) * BLOCK_SIZE
            + (block % BLOCKS_PER_HASH_TABLE) * HASH_ENTRY_SIZE
    }

    /// The block that follows `block` in its file, from the hash entry.
    fn next_block(&self, storage: &dyn ReadAt, block: u32) -> Result<u32> {
        let entry = storage.read_vec(
            self.hash_entry_offset(block as u64),
            HASH_ENTRY_SIZE as usize,
        )?;
        Bytes::new(&entry).u24_be(HASH_ENTRY_NEXT_BLOCK)
    }

    /// The `count` blocks of a file starting at `first`, following hash-entry links.
    fn chain(&self, storage: &dyn ReadAt, first: u32, count: u32) -> Result<Vec<u32>> {
        let mut blocks = Vec::with_capacity(count as usize);
        let mut block = first;
        for index in 0..count {
            if block > MAX_BLOCK {
                return Err(Error::malformed("STFS block chain leaves the 24-bit range"));
            }
            blocks.push(block);
            if index + 1 < count {
                block = self.next_block(storage, block)?;
            }
        }
        Ok(blocks)
    }
}

#[derive(Clone, Debug)]
struct Node {
    name: String,
    directory: bool,
    consecutive: bool,
    parent: u16,
    first_block: u32,
    blocks: u32,
    size: u32,
}

pub struct StfsVolume {
    storage: Arc<dyn ReadAt>,
    layout: Layout,
    nodes: Vec<Node>,
}

impl StfsVolume {
    /// Opens the file system of a package; `header_size` is XContent field 0x340.
    pub fn open(
        storage: Arc<dyn ReadAt>,
        header_size: u32,
        descriptor: StfsDescriptor,
    ) -> Result<Self> {
        let layout = Layout::new(header_size, &descriptor);
        if descriptor.file_table_blocks as u32 > MAX_FILE_TABLE_BLOCKS {
            return Err(Error::malformed("STFS file table is too large"));
        }
        let table_blocks = layout.chain(
            storage.as_ref(),
            descriptor.file_table_first_block,
            descriptor.file_table_blocks as u32,
        )?;
        let mut nodes = Vec::new();
        'blocks: for block in table_blocks {
            let raw = storage.read_vec(layout.data_offset(block as u64), BLOCK_SIZE as usize)?;
            for entry in raw.chunks_exact(FILE_ENTRY_SIZE) {
                let entry = Bytes::new(entry);
                let flags = entry.u8(FILE_ENTRY_FLAGS)?;
                let name_length = (flags & FLAGS_NAME_LENGTH_MASK) as usize;
                if name_length == 0 {
                    break 'blocks;
                }
                if name_length > FILE_ENTRY_NAME_MAX {
                    return Err(Error::malformed("STFS file name longer than its field"));
                }
                nodes.push(Node {
                    name: entry.text(FILE_ENTRY_NAME, name_length)?,
                    directory: flags & FLAG_DIRECTORY != 0,
                    consecutive: flags & FLAG_CONSECUTIVE_BLOCKS != 0,
                    parent: entry.u16_be(FILE_ENTRY_PARENT)?,
                    first_block: entry.u24_le(FILE_ENTRY_FIRST_BLOCK)?,
                    blocks: entry.u24_le(FILE_ENTRY_BLOCKS)?,
                    size: entry.u32_be(FILE_ENTRY_SIZE_BYTES)?,
                });
            }
        }
        Ok(Self {
            storage,
            layout,
            nodes,
        })
    }

    /// Index of the directory node at `relative`; `ROOT_PARENT` for the root.
    fn resolve(&self, relative: &str) -> Result<(u16, Option<&Node>)> {
        let mut parent = ROOT_PARENT;
        let mut current = None;
        for component in path::components(relative) {
            if current.is_some_and(|node: &Node| !node.directory) {
                return Err(Error::NotFound(relative.to_string()));
            }
            let (index, node) = self
                .nodes
                .iter()
                .enumerate()
                .find(|(_, node)| node.parent == parent && path::same_name(&node.name, component))
                .ok_or_else(|| Error::NotFound(relative.to_string()))?;
            parent = index as u16;
            current = Some(node);
        }
        Ok((parent, current))
    }
}

impl Volume for StfsVolume {
    fn read_dir(&self, relative: &str) -> Result<Vec<Entry>> {
        let (index, node) = self.resolve(relative)?;
        if node.is_some_and(|node| !node.directory) {
            return Err(Error::NotFound(relative.to_string()));
        }
        let mut entries: Vec<Entry> = self
            .nodes
            .iter()
            .filter(|child| child.parent == index)
            .map(|child| Entry {
                name: child.name.clone(),
                kind: if child.directory {
                    EntryKind::Directory
                } else {
                    EntryKind::File
                },
                size: if child.directory {
                    0
                } else {
                    child.size as u64
                },
            })
            .collect();
        entries.sort_by_key(|entry| entry.name.to_ascii_lowercase());
        Ok(entries)
    }

    fn open(&self, relative: &str) -> Result<Arc<dyn ReadAt>> {
        let (_, node) = self.resolve(relative)?;
        let node = node
            .filter(|node| !node.directory)
            .ok_or_else(|| Error::NotFound(relative.to_string()))?;
        let needed = (node.size as u64).div_ceil(BLOCK_SIZE);
        if needed > node.blocks as u64 {
            return Err(Error::malformed(format!(
                "{relative}: size exceeds its blocks"
            )));
        }
        let blocks = if node.consecutive {
            Blocks::Consecutive(node.first_block)
        } else {
            Blocks::Listed(self.layout.chain(
                self.storage.as_ref(),
                node.first_block,
                needed as u32,
            )?)
        };
        Ok(Arc::new(StfsFile {
            storage: self.storage.clone(),
            layout: self.layout,
            blocks,
            size: node.size as u64,
        }))
    }
}

enum Blocks {
    Consecutive(u32),
    Listed(Vec<u32>),
}

struct StfsFile {
    storage: Arc<dyn ReadAt>,
    layout: Layout,
    blocks: Blocks,
    size: u64,
}

impl ReadAt for StfsFile {
    fn len(&self) -> u64 {
        self.size
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<()> {
        check_range(offset, buffer.len(), self.size)?;
        let mut done = 0usize;
        while done < buffer.len() {
            let position = offset + done as u64;
            let index = position / BLOCK_SIZE;
            let within = position % BLOCK_SIZE;
            let chunk = ((BLOCK_SIZE - within) as usize).min(buffer.len() - done);
            let block = match &self.blocks {
                Blocks::Consecutive(first) => *first as u64 + index,
                Blocks::Listed(list) => list[index as usize] as u64,
            };
            self.storage.read_at(
                self.layout.data_offset(block) + within,
                &mut buffer[done..done + chunk],
            )?;
            done += chunk;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::MemoryStorage;

    const HEADER_SIZE: u32 = 0xAD0E;

    fn single_copy() -> Layout {
        Layout::new(
            HEADER_SIZE,
            &StfsDescriptor {
                block_separation: SEPARATION_SINGLE_TABLE_COPY,
                file_table_blocks: 1,
                file_table_first_block: 0,
                allocated_blocks: 0,
            },
        )
    }

    #[test]
    fn data_blocks_skip_the_hash_tables_before_them() {
        let layout = single_copy();
        assert_eq!(layout.first_block_offset, 0xB000);
        // [L0][0xAA data][L1][L0][data...]
        assert_eq!(layout.data_backing(0), 1);
        assert_eq!(layout.data_backing(0xA9), 0xAA);
        assert_eq!(layout.level0_backing(0xAA), 0xAC);
        assert_eq!(layout.data_backing(0xAA), 0xAD);
    }

    fn entry(name: &str, flags: u8, first: u32, blocks: u32, size: u32, parent: u16) -> Vec<u8> {
        let mut out = vec![0u8; FILE_ENTRY_SIZE];
        out[..name.len()].copy_from_slice(name.as_bytes());
        out[FILE_ENTRY_FLAGS] = flags | name.len() as u8;
        out[FILE_ENTRY_BLOCKS..FILE_ENTRY_BLOCKS + 3].copy_from_slice(&blocks.to_le_bytes()[..3]);
        out[FILE_ENTRY_FIRST_BLOCK..FILE_ENTRY_FIRST_BLOCK + 3]
            .copy_from_slice(&first.to_le_bytes()[..3]);
        out[FILE_ENTRY_PARENT..FILE_ENTRY_PARENT + 2].copy_from_slice(&parent.to_be_bytes());
        out[FILE_ENTRY_SIZE_BYTES..FILE_ENTRY_SIZE_BYTES + 4].copy_from_slice(&size.to_be_bytes());
        out
    }

    /// Package: file table in block 0, `media/` with `a.bin` in blocks 1 and 3 (linked through
    /// the hash table), `default.xex` consecutive in block 2.
    fn package() -> Vec<u8> {
        let layout = single_copy();
        let mut image = vec![0u8; layout.data_offset(4) as usize];
        let mut table = Vec::new();
        table.extend(entry("media", FLAG_DIRECTORY, 0, 0, 0, ROOT_PARENT));
        table.extend(entry(
            "default.xex",
            FLAG_CONSECUTIVE_BLOCKS,
            2,
            1,
            4,
            ROOT_PARENT,
        ));
        table.extend(entry("a.bin", 0, 1, 2, 0x1002, 0));
        let at = layout.data_offset(0) as usize;
        image[at..at + table.len()].copy_from_slice(&table);
        let at = layout.data_offset(2) as usize;
        image[at..at + 4].copy_from_slice(b"XEX2");
        let at = layout.data_offset(1) as usize + 0xFFF;
        image[at] = b'A';
        let at = layout.data_offset(3) as usize;
        image[at] = b'B';
        let link = layout.hash_entry_offset(1) as usize + HASH_ENTRY_NEXT_BLOCK;
        image[link..link + 3].copy_from_slice(&[0, 0, 3]);
        image
    }

    fn open_package() -> StfsVolume {
        let descriptor = StfsDescriptor {
            block_separation: SEPARATION_SINGLE_TABLE_COPY,
            file_table_blocks: 1,
            file_table_first_block: 0,
            allocated_blocks: 4,
        };
        StfsVolume::open(
            Arc::new(MemoryStorage::new(package())),
            HEADER_SIZE,
            descriptor,
        )
        .unwrap()
    }

    #[test]
    fn lists_the_file_table_tree() {
        let volume = open_package();
        let root: Vec<_> = volume
            .read_dir("")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(root, ["default.xex", "media"]);
        assert_eq!(volume.read_dir("MEDIA").unwrap()[0].size, 0x1002);
    }

    #[test]
    fn reads_consecutive_and_linked_files() {
        let volume = open_package();
        assert_eq!(
            volume.open("default.xex").unwrap().read_vec(0, 4).unwrap(),
            b"XEX2"
        );
        assert_eq!(
            volume
                .open("media/a.bin")
                .unwrap()
                .read_vec(0xFFF, 2)
                .unwrap(),
            b"AB"
        );
    }
}
