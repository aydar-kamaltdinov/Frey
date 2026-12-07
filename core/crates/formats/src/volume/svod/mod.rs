// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! SVOD: the data files of a Games on Demand package, reassembled into one logical GDFX image.
//!
//! Each `DataNNNN` file interleaves hash blocks with data blocks:
//! `[master hash] ([hash] [0xCC data blocks]) × 0xCB`. We skip the hash blocks (integrity is the
//! dumping tool's concern, not the emulator's) and expose the data blocks as one contiguous
//! storage, on top of which the ordinary GDFX reader runs.
//!
//! Layout source: this module's `constants` (Free60 notes and the project's own dump checks).
//! Reads join consecutive data blocks within a group; a read never includes a hash block or
//! crosses into another data file. The logical range is checked before any backing read.

pub mod constants;

use std::sync::Arc;

use self::constants::*;
use super::gdfx::GdfxVolume;
use crate::error::{Error, Result};
use crate::storage::{check_range, ReadAt};

/// Name of data file `index` inside the `.data` directory.
pub fn data_file_name(index: u32) -> String {
    format!("{DATA_FILE_PREFIX}{index:04}")
}

pub struct SvodStorage {
    files: Vec<Arc<dyn ReadAt>>,
    length: u64,
}

impl SvodStorage {
    /// `data_blocks` is the descriptor's data block count; it bounds the logical image.
    pub fn new(files: Vec<Arc<dyn ReadAt>>, data_blocks: u64) -> Result<Self> {
        if files.is_empty() {
            return Err(Error::malformed("SVOD package without data files"));
        }
        let length = data_blocks
            .checked_mul(BLOCK_SIZE)
            .ok_or_else(|| Error::malformed("SVOD data block count overflows"))?;
        let capacity = files.len() as u64 * DATA_BLOCKS_PER_FILE * BLOCK_SIZE;
        if length > capacity {
            return Err(Error::malformed(format!(
                "SVOD claims {data_blocks:#x} blocks but {} data files hold at most {:#x}",
                files.len(),
                capacity / BLOCK_SIZE
            )));
        }
        Ok(Self { files, length })
    }

    /// Physical location of logical data block `block`: (file index, byte offset in the file).
    fn locate(block: u64) -> (usize, u64) {
        let file = block / DATA_BLOCKS_PER_FILE;
        let in_file = block % DATA_BLOCKS_PER_FILE;
        let group = in_file / DATA_BLOCKS_PER_GROUP;
        let in_group = in_file % DATA_BLOCKS_PER_GROUP;
        let offset = MASTER_HASH_BLOCKS * BLOCK_SIZE
            + group * GROUP_SIZE
            + HASH_BLOCKS_PER_GROUP * BLOCK_SIZE
            + in_group * BLOCK_SIZE;
        (file as usize, offset)
    }
}

impl ReadAt for SvodStorage {
    fn len(&self) -> u64 {
        self.length
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<()> {
        check_range(offset, buffer.len(), self.length)?;
        let mut done = 0usize;
        while done < buffer.len() {
            let position = offset + done as u64;
            let within = position % BLOCK_SIZE;
            // All data blocks of one group are physically consecutive. Stop at its next
            // hash table (also the end of the file for the final group), not every 4 KiB.
            let group_bytes = DATA_BLOCKS_PER_GROUP * BLOCK_SIZE;
            let contiguous = group_bytes - position % group_bytes;
            let chunk = contiguous.min((buffer.len() - done) as u64) as usize;
            let (file, physical) = Self::locate(position / BLOCK_SIZE);
            let storage = self
                .files
                .get(file)
                .ok_or_else(|| Error::malformed(format!("SVOD data file {file} is missing")))?;
            storage.read_at(physical + within, &mut buffer[done..done + chunk])?;
            done += chunk;
        }
        Ok(())
    }
}

/// Opens the GDFX image of a GOD package from its data files.
pub fn open(files: Vec<Arc<dyn ReadAt>>, data_blocks: u64, flags: u8) -> Result<GdfxVolume> {
    if flags & FLAG_ENHANCED_GDF_LAYOUT != 0 {
        return Err(Error::unsupported(
            "SVOD with enhanced GDF layout (no sample dump checked yet)",
        ));
    }
    let storage: Arc<dyn ReadAt> = Arc::new(SvodStorage::new(files, data_blocks)?);
    GdfxVolume::open_at(storage, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::MemoryStorage;
    use crate::volume::gdfx::tests::sample_image;
    use crate::volume::Volume;

    /// Lays logical blocks out the way a GOD data file stores them.
    fn data_file(logical: &[u8]) -> Vec<u8> {
        let blocks = logical.len().div_ceil(BLOCK_SIZE as usize) as u64;
        let (_, last) = SvodStorage::locate(blocks - 1);
        let mut file = vec![0xEEu8; (last + BLOCK_SIZE) as usize];
        for block in 0..blocks {
            let (_, physical) = SvodStorage::locate(block);
            let start = (block * BLOCK_SIZE) as usize;
            let end = (start + BLOCK_SIZE as usize).min(logical.len());
            file[physical as usize..physical as usize + end - start]
                .copy_from_slice(&logical[start..end]);
        }
        file
    }

    #[test]
    fn first_blocks_follow_the_master_and_group_hash_blocks() {
        // Forza Horizon 2: logical 0x10000 (GDFX descriptor) is at 0x12000 of Data0000
        assert_eq!(SvodStorage::locate(0x10), (0, 0x12000));
        assert_eq!(
            SvodStorage::locate(DATA_BLOCKS_PER_GROUP),
            (0, 0x1000 + GROUP_SIZE + 0x1000)
        );
        assert_eq!(SvodStorage::locate(DATA_BLOCKS_PER_FILE), (1, 0x2000));
    }

    #[test]
    fn reads_across_hash_blocks() {
        let logical: Vec<u8> = (0..(DATA_BLOCKS_PER_GROUP + 2) * BLOCK_SIZE)
            .map(|i| (i / BLOCK_SIZE) as u8)
            .collect();
        let file: Arc<dyn ReadAt> = Arc::new(MemoryStorage::new(data_file(&logical)));
        let storage = SvodStorage::new(vec![file], DATA_BLOCKS_PER_GROUP + 2).unwrap();
        let at = (DATA_BLOCKS_PER_GROUP - 1) * BLOCK_SIZE + 0xFFE;
        let bytes = storage.read_vec(at, 4).unwrap();
        assert_eq!(bytes, logical[at as usize..at as usize + 4]);
    }

    struct RecordingStorage {
        inner: MemoryStorage,
        reads: std::sync::Mutex<Vec<(u64, usize)>>,
    }

    impl RecordingStorage {
        fn new(data: Vec<u8>) -> Self {
            Self {
                inner: MemoryStorage::new(data),
                reads: std::sync::Mutex::new(Vec::new()),
            }
        }
    }

    impl ReadAt for RecordingStorage {
        fn len(&self) -> u64 {
            self.inner.len()
        }

        fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<()> {
            self.reads.lock().unwrap().push((offset, buffer.len()));
            self.inner.read_at(offset, buffer)
        }
    }

    #[test]
    fn consecutive_blocks_use_one_backing_read() {
        let logical: Vec<u8> = (0..DATA_BLOCKS_PER_GROUP * BLOCK_SIZE)
            .map(|i| (i / BLOCK_SIZE) as u8)
            .collect();
        let file = Arc::new(RecordingStorage::new(data_file(&logical)));
        let storage = SvodStorage::new(vec![file.clone()], DATA_BLOCKS_PER_GROUP).unwrap();
        let offset = 13;
        let length = 64 * BLOCK_SIZE as usize;
        assert_eq!(
            storage.read_vec(offset, length).unwrap(),
            logical[offset as usize..offset as usize + length]
        );
        assert_eq!(
            *file.reads.lock().unwrap(),
            [(2 * BLOCK_SIZE + offset, length)]
        );
    }

    #[test]
    fn large_reads_stop_at_each_hash_table() {
        let group_bytes = DATA_BLOCKS_PER_GROUP * BLOCK_SIZE;
        let logical: Vec<u8> = (0..3 * group_bytes)
            .map(|i| (i / BLOCK_SIZE) as u8)
            .collect();
        let file = Arc::new(RecordingStorage::new(data_file(&logical)));
        let storage = SvodStorage::new(vec![file.clone()], 3 * DATA_BLOCKS_PER_GROUP).unwrap();
        let offset = group_bytes - 17;
        let length = group_bytes as usize + 34;
        assert_eq!(
            storage.read_vec(offset, length).unwrap(),
            logical[offset as usize..offset as usize + length]
        );
        assert_eq!(
            *file.reads.lock().unwrap(),
            [
                (2 * BLOCK_SIZE + offset, 17),
                (2 * BLOCK_SIZE + GROUP_SIZE, group_bytes as usize),
                (2 * BLOCK_SIZE + 2 * GROUP_SIZE, 17),
            ]
        );
    }

    /// A sparse data file: only the tail/head of two files is needed to test their boundary.
    struct FilledStorage {
        value: u8,
        reads: std::sync::Mutex<Vec<(u64, usize)>>,
    }

    impl ReadAt for FilledStorage {
        fn len(&self) -> u64 {
            MASTER_HASH_BLOCKS * BLOCK_SIZE + GROUPS_PER_FILE * GROUP_SIZE
        }

        fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<()> {
            check_range(offset, buffer.len(), self.len())?;
            self.reads.lock().unwrap().push((offset, buffer.len()));
            buffer.fill(self.value);
            Ok(())
        }
    }

    #[test]
    fn reads_split_at_data_file_boundaries_and_respect_logical_eof() {
        let first = Arc::new(FilledStorage {
            value: b'A',
            reads: std::sync::Mutex::new(Vec::new()),
        });
        let second = Arc::new(FilledStorage {
            value: b'B',
            reads: std::sync::Mutex::new(Vec::new()),
        });
        let storage = SvodStorage::new(
            vec![first.clone(), second.clone()],
            DATA_BLOCKS_PER_FILE + 1,
        )
        .unwrap();
        let offset = DATA_BLOCKS_PER_FILE * BLOCK_SIZE - 7;
        assert_eq!(storage.read_vec(offset, 16).unwrap(), b"AAAAAAABBBBBBBBB");
        assert_eq!(*first.reads.lock().unwrap(), [(first.len() - 7, 7)]);
        assert_eq!(*second.reads.lock().unwrap(), [(2 * BLOCK_SIZE, 9)]);

        // EOF is the descriptor's size, even when the backing file contains more bytes.
        assert!(storage.read_vec(storage.len() - 1, 2).is_err());
        assert!(storage.read_vec(u64::MAX, 1).is_err());
        assert!(storage.read_vec(storage.len(), 0).unwrap().is_empty());
        assert_eq!(first.reads.lock().unwrap().len(), 1);
        assert_eq!(second.reads.lock().unwrap().len(), 1);
    }

    #[test]
    fn opens_the_gdfx_image_inside() {
        let file: Arc<dyn ReadAt> = Arc::new(MemoryStorage::new(data_file(&sample_image(0))));
        let blocks = sample_image(0).len() as u64 / BLOCK_SIZE;
        let volume = open(vec![file], blocks, 0).unwrap();
        assert_eq!(
            volume.open("NFS/ZDIR.BIN").unwrap().read_vec(0, 3).unwrap(),
            b"dir"
        );
    }

    #[test]
    fn rejects_more_blocks_than_the_files_hold() {
        let file: Arc<dyn ReadAt> = Arc::new(MemoryStorage::new(vec![0; 16]));
        assert!(SvodStorage::new(vec![file], DATA_BLOCKS_PER_FILE + 1).is_err());
    }
}
