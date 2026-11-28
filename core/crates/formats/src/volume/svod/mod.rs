// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! SVOD: the data files of a Games on Demand package, reassembled into one logical GDFX image.
//!
//! Each `DataNNNN` file interleaves hash blocks with data blocks:
//! `[master hash] ([hash] [0xCC data blocks]) × 0xCB`. We skip the hash blocks (integrity is the
//! dumping tool's concern, not the emulator's) and expose the data blocks as one contiguous
//! storage, on top of which the ordinary GDFX reader runs.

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
            let chunk = ((BLOCK_SIZE - within) as usize).min(buffer.len() - done);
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
