// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! One file-tree interface over every dump format.
//!
//! The emulator never needs to know whether a game came as an extracted folder, a disc image
//! or a Games on Demand package: the guest file system sits on a `Volume` (decision F4).

pub mod folder;
pub mod gdfx;
pub mod stfs;
pub mod svod;
pub mod zarchive;

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::path;
use crate::storage::ReadAt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryKind {
    File,
    Directory,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    pub kind: EntryKind,
    /// File size in bytes; 0 for directories
    pub size: u64,
}

impl Entry {
    pub fn is_directory(&self) -> bool {
        self.kind == EntryKind::Directory
    }
}

pub trait Volume: Send + Sync {
    /// Entries of the directory at `path` (`""` is the root), sorted by name.
    fn read_dir(&self, path: &str) -> Result<Vec<Entry>>;

    /// Opens the file at `path` for random-access reads.
    fn open(&self, path: &str) -> Result<Arc<dyn ReadAt>>;

    /// The entry at `path`, if any; the root itself has no entry.
    fn entry(&self, path: &str) -> Result<Option<Entry>> {
        let (parent, name) = path::split_last(path);
        let Some(name) = name else {
            return Ok(None);
        };
        let entries = match self.read_dir(&parent.join("/")) {
            Ok(entries) => entries,
            Err(Error::NotFound(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        Ok(entries
            .into_iter()
            .find(|entry| path::same_name(&entry.name, name)))
    }
}

/// Every file of the volume as (path, size), depth-first, for listings and tests.
pub fn walk_files(volume: &dyn Volume) -> Result<Vec<(String, u64)>> {
    const MAX_DEPTH: usize = 64;
    let mut files = Vec::new();
    let mut pending = vec![(String::new(), 0usize)];
    while let Some((directory, depth)) = pending.pop() {
        if depth > MAX_DEPTH {
            return Err(Error::malformed("directory nesting deeper than 64 levels"));
        }
        for entry in volume.read_dir(&directory)? {
            let full = if directory.is_empty() {
                entry.name.clone()
            } else {
                format!("{directory}/{}", entry.name)
            };
            match entry.kind {
                EntryKind::Directory => pending.push((full, depth + 1)),
                EntryKind::File => files.push((full, entry.size)),
            }
        }
    }
    files.sort();
    Ok(files)
}
