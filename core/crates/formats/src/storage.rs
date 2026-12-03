// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Random-access byte sources.
//!
//! `ReadAt` reads at an absolute offset with no shared cursor, so one source can serve several
//! guest threads and read workers at once. On Android a source is a descriptor from the Storage
//! Access Framework; on the desktop it is a plain file.
//!
//! Reads from SD/FUSE take tens of milliseconds, so callers in
//! the emulator must not issue them under the big kernel lock. This module only provides the
//! reads; scheduling them off the lock is the job of the system layer.

use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::Arc;

use crate::error::{Error, Result};

pub trait ReadAt: Send + Sync {
    /// Total size in bytes.
    fn len(&self) -> u64;

    /// Fills `buffer` from `offset`; a read past the end is an error, never a short read.
    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<()>;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Where the bytes lie in the image they come from (a disc image's byte offset of a file's
    /// first byte), when known: the order files are placed in (`NtQueryInformationFile` class
    /// 26). None for files read from a folder.
    fn image_offset(&self) -> Option<u64> {
        None
    }

    /// Reads `length` bytes from `offset` into a new buffer.
    fn read_vec(&self, offset: u64, length: usize) -> Result<Vec<u8>> {
        let mut buffer = vec![0; length];
        self.read_at(offset, &mut buffer)?;
        Ok(buffer)
    }
}

/// Fails a read that does not fit inside a source of `length` bytes.
pub fn check_range(offset: u64, wanted: usize, length: u64) -> Result<()> {
    let end = offset.checked_add(wanted as u64);
    match end {
        Some(end) if end <= length => Ok(()),
        _ => Err(Error::Io(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("read {offset:#x}+{wanted:#x} past the end ({length:#x} bytes)"),
        ))),
    }
}

/// A host file (desktop) or a file opened from a raw descriptor (Android).
pub struct FileStorage {
    file: File,
    length: u64,
}

impl FileStorage {
    pub fn open(path: &Path) -> Result<Self> {
        Self::new(File::open(path)?)
    }

    pub fn new(file: File) -> Result<Self> {
        let length = file.metadata()?.len();
        Ok(Self { file, length })
    }
}

impl ReadAt for FileStorage {
    fn len(&self) -> u64 {
        self.length
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        check_range(offset, buffer.len(), self.length)?;
        self.file.read_exact_at(buffer, offset)?;
        Ok(())
    }
}

/// Bytes held in memory: decoded images, test fixtures.
pub struct MemoryStorage {
    data: Arc<[u8]>,
}

impl MemoryStorage {
    pub fn new(data: impl Into<Arc<[u8]>>) -> Self {
        Self { data: data.into() }
    }
}

impl ReadAt for MemoryStorage {
    fn len(&self) -> u64 {
        self.data.len() as u64
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<()> {
        check_range(offset, buffer.len(), self.len())?;
        let start = offset as usize;
        buffer.copy_from_slice(&self.data[start..start + buffer.len()]);
        Ok(())
    }
}

/// A contiguous window of another source: a file inside a disc image.
pub struct SubStorage {
    inner: Arc<dyn ReadAt>,
    offset: u64,
    length: u64,
}

impl SubStorage {
    pub fn new(inner: Arc<dyn ReadAt>, offset: u64, length: u64) -> Result<Self> {
        let end = offset.checked_add(length);
        if end.is_none_or(|end| end > inner.len()) {
            return Err(Error::malformed(format!(
                "window {offset:#x}+{length:#x} past the end of its source ({:#x} bytes)",
                inner.len()
            )));
        }
        Ok(Self {
            inner,
            offset,
            length,
        })
    }
}

impl ReadAt for SubStorage {
    fn len(&self) -> u64 {
        self.length
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<()> {
        check_range(offset, buffer.len(), self.length)?;
        self.inner.read_at(self.offset + offset, buffer)
    }

    /// Its start in the storage it is a part of, inside that storage's own place
    fn image_offset(&self) -> Option<u64> {
        Some(self.inner.image_offset().unwrap_or(0) + self.offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_know_their_place_in_the_image() {
        let image: Arc<dyn ReadAt> = Arc::new(MemoryStorage::new(vec![0; 0x4000]));
        assert_eq!(image.image_offset(), None);
        let partition: Arc<dyn ReadAt> = Arc::new(SubStorage::new(image, 0x1000, 0x2000).unwrap());
        let file = SubStorage::new(partition, 0x800, 0x100).unwrap();
        assert_eq!(file.image_offset(), Some(0x1800));
    }

    #[test]
    fn memory_reads_are_exact() {
        let storage = MemoryStorage::new(vec![1, 2, 3, 4]);
        let mut buffer = [0; 2];
        storage.read_at(1, &mut buffer).unwrap();
        assert_eq!(buffer, [2, 3]);
        assert!(storage.read_at(3, &mut buffer).is_err());
    }

    #[test]
    fn sub_storage_is_relative_and_bounded() {
        let inner: Arc<dyn ReadAt> = Arc::new(MemoryStorage::new(vec![0, 1, 2, 3, 4, 5]));
        let window = SubStorage::new(inner.clone(), 2, 3).unwrap();
        assert_eq!(window.read_vec(0, 3).unwrap(), [2, 3, 4]);
        assert!(window.read_vec(1, 3).is_err());
        assert!(SubStorage::new(inner, 4, 3).is_err());
    }
}
