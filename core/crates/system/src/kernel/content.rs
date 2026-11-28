// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Content packages (saves) titles create with XamContentCreate, kept in memory.
//!
//! A title creates or opens a package by its XCONTENT_DATA (content type, file name) and mounts
//! it under a root name of its choice (`save:`); then it writes and reads files there through
//! the ordinary file calls. Packages live for the run only: every run starts with no saves,
//! which keeps test scenarios repeatable (keeping them on the host is a later step).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use frey_formats::storage::ReadAt;
use frey_formats::volume::{Entry, EntryKind, Volume};
use frey_formats::{Error, Result};

/// A file of a package: its bytes, shared by every handle open on it.
#[derive(Default)]
pub struct ContentFile {
    pub data: Mutex<Vec<u8>>,
}

impl ContentFile {
    /// Writes `bytes` at `offset`, growing the file (with zeros) as needed.
    pub fn write_at(&self, offset: u64, bytes: &[u8]) {
        let mut data = self.data.lock().unwrap();
        let end = offset as usize + bytes.len();
        if data.len() < end {
            data.resize(end, 0);
        }
        data[offset as usize..end].copy_from_slice(bytes);
    }

    pub fn set_len(&self, length: u64) {
        self.data.lock().unwrap().resize(length as usize, 0);
    }
}

impl ReadAt for ContentFile {
    fn len(&self) -> u64 {
        self.data.lock().unwrap().len() as u64
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<()> {
        let data = self.data.lock().unwrap();
        let end = offset as usize + buffer.len();
        if end > data.len() {
            return Err(Error::malformed(format!(
                "content read {offset:#x}+{:#x} past {:#x}",
                buffer.len(),
                data.len()
            )));
        }
        buffer.copy_from_slice(&data[offset as usize..end]);
        Ok(())
    }
}

/// One package: files and directories by lowercase `/`-separated path (names keep their case).
#[derive(Default)]
pub struct ContentVolume {
    files: Mutex<BTreeMap<String, (String, Arc<ContentFile>)>>,
    directories: Mutex<BTreeSet<String>>,
}

impl ContentVolume {
    /// The file at `path`, created empty when missing; `truncate` empties an existing one.
    pub fn create(&self, path: &str, truncate: bool) -> Arc<ContentFile> {
        let mut files = self.files.lock().unwrap();
        let (_, file) = files
            .entry(path.to_ascii_lowercase())
            .or_insert_with(|| (path.to_string(), Arc::default()));
        if truncate {
            file.set_len(0);
        }
        file.clone()
    }

    pub fn create_directory(&self, path: &str) {
        self.directories
            .lock()
            .unwrap()
            .insert(path.to_ascii_lowercase());
    }

    /// The file at `path`, if any.
    pub fn file(&self, path: &str) -> Option<Arc<ContentFile>> {
        let files = self.files.lock().unwrap();
        files
            .get(&path.to_ascii_lowercase())
            .map(|(_, file)| file.clone())
    }

    /// Removes the file or directory at `path` (FileDispositionInformation); false when absent.
    /// Open handles keep the file's data
    pub fn remove(&self, path: &str) -> bool {
        let path = path.to_ascii_lowercase();
        self.files.lock().unwrap().remove(&path).is_some()
            || self.directories.lock().unwrap().remove(&path)
    }

    pub fn is_empty(&self) -> bool {
        self.files.lock().unwrap().is_empty() && self.directories.lock().unwrap().is_empty()
    }

    fn is_directory(&self, path: &str) -> bool {
        let path = path.to_ascii_lowercase();
        path.is_empty() || self.directories.lock().unwrap().contains(&path)
    }
}

/// The direct child of `directory` (lowercase) that `path` lies under, if any, and whether it
/// is `path` itself.
fn child<'a>(directory: &str, path: &'a str) -> Option<(&'a str, bool)> {
    let rest = if directory.is_empty() {
        path
    } else {
        path.strip_prefix(directory)?.strip_prefix('/')?
    };
    Some(match rest.split_once('/') {
        Some((first, _)) => (first, false),
        None => (rest, true),
    })
}

impl Volume for ContentVolume {
    fn read_dir(&self, path: &str) -> Result<Vec<Entry>> {
        if !self.is_directory(path) {
            return Err(Error::NotFound(path.to_string()));
        }
        let directory = path.to_ascii_lowercase();
        let mut entries: BTreeMap<String, Entry> = BTreeMap::new();
        for (key, (name, file)) in self.files.lock().unwrap().iter() {
            let Some((first, is_file)) = child(&directory, key) else {
                continue;
            };
            let display = name.rsplit('/').next().unwrap_or(name);
            let entry = if is_file {
                Entry {
                    name: display.to_string(),
                    kind: EntryKind::File,
                    size: file.len(),
                }
            } else {
                Entry {
                    name: first.to_string(),
                    kind: EntryKind::Directory,
                    size: 0,
                }
            };
            entries.insert(first.to_string(), entry);
        }
        for key in self.directories.lock().unwrap().iter() {
            if let Some((first, _)) = child(&directory, key) {
                entries.entry(first.to_string()).or_insert(Entry {
                    name: first.to_string(),
                    kind: EntryKind::Directory,
                    size: 0,
                });
            }
        }
        Ok(entries.into_values().collect())
    }

    fn open(&self, path: &str) -> Result<Arc<dyn ReadAt>> {
        match self.file(path) {
            Some(file) => Ok(file),
            None => Err(Error::NotFound(path.to_string())),
        }
    }
}

/// Every package of the run, by (content type, file name), and the roots they are mounted at.
#[derive(Default)]
pub struct Content {
    packages: BTreeMap<(u32, String), Arc<ContentVolume>>,
    /// Lowercase root (`save:`) → mounted package
    pub mounts: BTreeMap<String, Arc<ContentVolume>>,
    /// Lowercase root → a read-only package from the disc (XamContentOpenFile)
    pub read_only: BTreeMap<String, Arc<dyn Volume>>,
}

impl Content {
    pub fn package(&self, content_type: u32, name: &str) -> Option<Arc<ContentVolume>> {
        self.packages
            .get(&(content_type, name.to_ascii_lowercase()))
            .cloned()
    }

    /// Creates the package, empty (replacing an existing one).
    pub fn create(&mut self, content_type: u32, name: &str) -> Arc<ContentVolume> {
        let package = Arc::new(ContentVolume::default());
        self.packages
            .insert((content_type, name.to_ascii_lowercase()), package.clone());
        package
    }

    pub fn mount(&mut self, root: &str, package: Arc<ContentVolume>) {
        self.mounts.insert(mount_key(root), package);
    }

    /// Unmounts `root`; false when nothing was mounted there.
    pub fn unmount(&mut self, root: &str) -> bool {
        let key = mount_key(root);
        self.mounts.remove(&key).is_some() | self.read_only.remove(&key).is_some()
    }

    /// (content type, file name) of every package, for enumerations.
    /// Removes a package (a mounted one stays usable through its mount); whether it existed
    pub fn delete(&mut self, content_type: u32, name: &str) -> bool {
        self.packages
            .remove(&(content_type, name.to_string()))
            .is_some()
    }

    pub fn list(&self) -> Vec<(u32, String)> {
        self.packages.keys().cloned().collect()
    }
}

/// `save` and `save:` both name the root `save:`
pub fn mount_key(root: &str) -> String {
    let root = root.to_ascii_lowercase();
    let root = root.trim_end_matches('\\');
    if root.ends_with(':') {
        root.to_string()
    } else {
        format!("{root}:")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn written_files_read_back_and_list() {
        let volume = ContentVolume::default();
        volume.create_directory("Data");
        let file = volume.create("Data/Profile.bin", false);
        file.write_at(4, &[1, 2, 3]);
        let mut bytes = [9; 7];
        volume
            .open("data/profile.bin")
            .unwrap()
            .read_at(0, &mut bytes)
            .unwrap();
        assert_eq!(bytes, [0, 0, 0, 0, 1, 2, 3]);
        let root = volume.read_dir("").unwrap();
        assert_eq!(root.len(), 1);
        assert!(root[0].is_directory());
        let data = volume.read_dir("data").unwrap();
        assert_eq!(data[0].name, "Profile.bin");
        assert_eq!(data[0].size, 7);
        assert!(volume.entry("Data/Profile.bin").unwrap().is_some());
        volume.create("data/profile.bin", true);
        assert_eq!(volume.file("DATA/PROFILE.BIN").unwrap().len(), 0);
    }
}
