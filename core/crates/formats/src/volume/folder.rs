// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! An extracted game: a directory holding `default.xex` and the game's files (NFS Most Wanted).
//!
//! Two sources share one implementation:
//! - a host directory (desktop, tests) — read through `std::fs`;
//! - a list of already opened files (Android: SAF descriptors collected by the app, which cannot
//!   hand the core a directory path).
//!
//! Names are matched without case: dumps copied through FAT/exFAT or macOS keep whatever case the
//! copying tool chose.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use super::{Entry, EntryKind, Volume};
use crate::error::{Error, Result};
use crate::path;
use crate::storage::{FileStorage, ReadAt};

/// Host files that are copying artefacts, never game content.
const IGNORED_NAMES: [&str; 2] = [".DS_Store", "Thumbs.db"];
/// macOS AppleDouble companions (`._name`).
const APPLE_DOUBLE_PREFIX: &str = "._";

fn ignored(name: &str) -> bool {
    IGNORED_NAMES.contains(&name) || name.starts_with(APPLE_DOUBLE_PREFIX)
}

pub struct FolderVolume {
    source: Source,
}

enum Source {
    Host(PathBuf),
    Files(FileTree),
}

/// Directory tree of opened files keyed by lowercase name.
#[derive(Default)]
struct FileTree {
    directories: BTreeMap<String, FileTree>,
    files: BTreeMap<String, (String, Arc<dyn ReadAt>)>,
    name: String,
}

impl FolderVolume {
    pub fn host(root: impl Into<PathBuf>) -> Self {
        Self {
            source: Source::Host(root.into()),
        }
    }

    /// Builds a volume from `(relative path, opened file)` pairs.
    pub fn from_files(files: Vec<(String, Arc<dyn ReadAt>)>) -> Result<Self> {
        let mut root = FileTree::default();
        for (relative, storage) in files {
            let (directories, name) = path::split_last(&relative);
            let name =
                name.ok_or_else(|| Error::malformed(format!("empty file path {relative:?}")))?;
            if ignored(name) {
                continue;
            }
            let mut node = &mut root;
            for directory in directories {
                node = node
                    .directories
                    .entry(directory.to_ascii_lowercase())
                    .or_insert_with(|| FileTree {
                        name: directory.to_string(),
                        ..FileTree::default()
                    });
            }
            node.files
                .insert(name.to_ascii_lowercase(), (name.to_string(), storage));
        }
        Ok(Self {
            source: Source::Files(root),
        })
    }

    /// Resolves `relative` against the host root, matching each component without case.
    fn host_path(root: &std::path::Path, relative: &str) -> Result<PathBuf> {
        let mut current = root.to_path_buf();
        for component in path::components(relative) {
            // A guest path stays beneath the volume: ".." opened host files next to it
            if component == ".." {
                return Err(Error::NotFound(relative.to_string()));
            }
            let exact = current.join(component);
            if exact.exists() {
                current = exact;
                continue;
            }
            let found = std::fs::read_dir(&current)?
                .filter_map(|entry| entry.ok())
                .find(|entry| path::same_name(&entry.file_name().to_string_lossy(), component));
            current = found
                .map(|entry| entry.path())
                .ok_or_else(|| Error::NotFound(relative.to_string()))?;
        }
        // Symbolic links inside the volume pointing out of it are refused too
        let (resolved, root) = (current.canonicalize()?, root.canonicalize()?);
        if !resolved.starts_with(&root) {
            return Err(Error::NotFound(relative.to_string()));
        }
        Ok(current)
    }
}

impl FileTree {
    fn directory(&self, relative: &str) -> Result<&FileTree> {
        let mut node = self;
        for component in path::components(relative) {
            node = node
                .directories
                .get(&component.to_ascii_lowercase())
                .ok_or_else(|| Error::NotFound(relative.to_string()))?;
        }
        Ok(node)
    }
}

impl Volume for FolderVolume {
    fn read_dir(&self, relative: &str) -> Result<Vec<Entry>> {
        let mut entries = Vec::new();
        match &self.source {
            Source::Host(root) => {
                let directory = Self::host_path(root, relative)?;
                if !directory.is_dir() {
                    return Err(Error::NotFound(relative.to_string()));
                }
                for item in std::fs::read_dir(directory)? {
                    let item = item?;
                    let name = item.file_name().to_string_lossy().into_owned();
                    if ignored(&name) {
                        continue;
                    }
                    let metadata = item.metadata()?;
                    let kind = if metadata.is_dir() {
                        EntryKind::Directory
                    } else {
                        EntryKind::File
                    };
                    let size = if metadata.is_dir() { 0 } else { metadata.len() };
                    entries.push(Entry { name, kind, size });
                }
            }
            Source::Files(tree) => {
                let node = tree.directory(relative)?;
                for child in node.directories.values() {
                    entries.push(Entry {
                        name: child.name.clone(),
                        kind: EntryKind::Directory,
                        size: 0,
                    });
                }
                for (name, storage) in node.files.values() {
                    entries.push(Entry {
                        name: name.clone(),
                        kind: EntryKind::File,
                        size: storage.len(),
                    });
                }
            }
        }
        entries.sort_by_key(|entry| entry.name.to_ascii_lowercase());
        Ok(entries)
    }

    fn open(&self, relative: &str) -> Result<Arc<dyn ReadAt>> {
        match &self.source {
            Source::Host(root) => {
                let file = Self::host_path(root, relative)?;
                if !file.is_file() {
                    return Err(Error::NotFound(relative.to_string()));
                }
                Ok(Arc::new(FileStorage::open(&file)?))
            }
            Source::Files(tree) => {
                let (directories, name) = path::split_last(relative);
                let name = name.ok_or_else(|| Error::NotFound(relative.to_string()))?;
                let node = tree.directory(&directories.join("/"))?;
                node.files
                    .get(&name.to_ascii_lowercase())
                    .map(|(_, storage)| storage.clone())
                    .ok_or_else(|| Error::NotFound(relative.to_string()))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::MemoryStorage;

    fn file(bytes: &[u8]) -> Arc<dyn ReadAt> {
        Arc::new(MemoryStorage::new(bytes.to_vec()))
    }

    #[test]
    fn opened_files_form_a_case_insensitive_tree() {
        let volume = FolderVolume::from_files(vec![
            ("default.xex".into(), file(b"XEX2")),
            ("NFS/ZDIR.BIN".into(), file(b"dir")),
            ("._default.xex".into(), file(b"junk")),
        ])
        .unwrap();
        let root = volume.read_dir("").unwrap();
        let names: Vec<_> = root.iter().map(|entry| entry.name.as_str()).collect();
        assert_eq!(names, ["default.xex", "NFS"]);
        assert_eq!(
            volume
                .open("nfs\\zdir.bin")
                .unwrap()
                .read_vec(0, 3)
                .unwrap(),
            b"dir"
        );
        assert!(matches!(
            volume.open("NFS/missing"),
            Err(Error::NotFound(_))
        ));
    }

    #[test]
    fn host_directories_match_names_without_case() {
        let root = std::env::temp_dir().join(format!("frey-folder-{}", std::process::id()));
        std::fs::create_dir_all(root.join("Movies")).unwrap();
        std::fs::write(root.join("Movies/Intro.wmv"), b"wmv").unwrap();
        let volume = FolderVolume::host(&root);
        assert_eq!(volume.open("movies/INTRO.WMV").unwrap().len(), 3);
        assert!(volume.entry("Movies").unwrap().unwrap().is_directory());
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[cfg(test)]
mod audit_frey_root {
    use super::*;
    #[test]
    fn audit_frey_host_volume_cannot_open_parent_file() {
        let base = std::env::temp_dir().join(format!("frey-audit-root-{}", std::process::id()));
        let root = base.join("volume");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(base.join("outside.txt"), b"synthetic audit marker").unwrap();
        let volume = FolderVolume::host(&root);
        let escaped = volume.open("../outside.txt").is_ok();
        std::fs::remove_dir_all(&base).unwrap();
        assert!(
            !escaped,
            "guest volume paths must stay beneath their mounted root"
        );
    }
}
