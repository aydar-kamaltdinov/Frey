// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Package snapshots. Keep small saves in memory to avoid holding a descriptor
//! per slot. A large installed archive stays on disk until the title edits it.

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::sync::Arc;

use frey_formats::storage::{check_range, FileStorage, ReadAt};
use frey_formats::Result;

const INLINE_LIMIT: u64 = 1024 * 1024;

#[derive(Clone)]
pub enum StoredFile {
    Memory(Arc<Vec<u8>>),
    // An open descriptor keeps the same contents across package replacement or deletion.
    Disk(Arc<FileStorage>),
}

impl Default for StoredFile {
    fn default() -> Self {
        Self::Memory(Arc::default())
    }
}

impl StoredFile {
    pub(super) fn open(path: &Path) -> io::Result<Self> {
        let source = FileStorage::open(path).map_err(io::Error::other)?;
        if source.len() > INLINE_LIMIT {
            return Ok(Self::Disk(Arc::new(source)));
        }
        let bytes = source
            .read_vec(0, source.len() as usize)
            .map_err(io::Error::other)?;
        Ok(Self::Memory(Arc::new(bytes)))
    }

    /// Preserve only the prefix that survives a resize. A failed read leaves
    /// the original file intact and shared snapshots never see the edit.
    pub fn edit(&mut self, keep: u64, change: impl FnOnce(&mut Vec<u8>)) -> Result<()> {
        match self {
            Self::Memory(bytes) => change(Arc::make_mut(bytes)),
            Self::Disk(source) => {
                let mut bytes = source.read_vec(0, keep.min(source.len()) as usize)?;
                change(&mut bytes);
                *self = Self::Memory(Arc::new(bytes));
            }
        }
        Ok(())
    }

    pub(super) fn save(&self, path: &Path) -> io::Result<()> {
        match self {
            Self::Memory(bytes) => std::fs::write(path, bytes.as_slice()),
            Self::Disk(source) => {
                // Another file in this package changed. Stream the unchanged
                // sibling into the staged directory without sharing a cursor.
                let mut output = File::create(path)?;
                let mut buffer = vec![0; INLINE_LIMIT as usize];
                let mut offset = 0;
                while offset < source.len() {
                    let count = (source.len() - offset).min(buffer.len() as u64) as usize;
                    source
                        .read_at(offset, &mut buffer[..count])
                        .map_err(io::Error::other)?;
                    output.write_all(&buffer[..count])?;
                    offset += count as u64;
                }
                Ok(())
            }
        }
    }
}

impl ReadAt for StoredFile {
    fn len(&self) -> u64 {
        match self {
            Self::Memory(bytes) => bytes.len() as u64,
            Self::Disk(source) => source.len(),
        }
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<()> {
        match self {
            Self::Memory(bytes) => {
                check_range(offset, buffer.len(), self.len())?;
                let start = offset as usize;
                buffer.copy_from_slice(&bytes[start..start + buffer.len()]);
                Ok(())
            }
            Self::Disk(source) => source.read_at(offset, buffer),
        }
    }
}
