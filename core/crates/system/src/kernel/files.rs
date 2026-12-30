// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The guest file system: device paths onto volumes, and the table of open files.
//!
//! Titles name files by NT object paths: `\Device\Cdrom0\NFS\ZDIR.BIN`, the drive aliases
//! `game:\...` and `d:\...`, or paths relative to an open directory handle. The game's own dump
//! (any format, `frey_formats::volume`) is mounted as the disc. Symbolic links created by the
//! title (ObCreateSymbolicLink) add aliases.
//!
//! Reads from SD storage can take tens of milliseconds; once
//! guest threads run on host threads, reads must leave the kernel lock. With the single-threaded
//! scheduler of stage 5 they are synchronous.

use frey_gpu::fast_hash::FastMap as HashMap;
use std::sync::Arc;

use frey_formats::storage::ReadAt;
use frey_formats::volume::{Entry, Volume};

use super::content::{Content, ContentFile, ContentVolume};

/// The disc device and the aliases titles use for it
pub const DISC_DEVICE: &str = "\\device\\cdrom0";
const DISC_ALIASES: [&str; 2] = ["game:", "d:"];
/// The NT prefix of drive-letter paths (`\??\d:\...`)
const DOS_DEVICES_PREFIX: &str = "\\??\\";

pub enum Node {
    File(Arc<dyn ReadAt>),
    Directory,
}

pub struct OpenFile {
    pub volume: Arc<dyn Volume>,
    /// The package the file is in, if any, and the file itself then (writable)
    pub content: Option<Arc<ContentVolume>>,
    pub writable: Option<Arc<ContentFile>>,
    /// Path inside the volume, `/`-separated, empty for the root
    pub path: String,
    pub node: Node,
    pub position: u64,
    /// Opened without FILE_SYNCHRONOUS_IO_*: reads with an event, APC or port report STATUS_PENDING
    pub asynchronous: bool,
    pub(crate) completion: Option<super::io_completion::Binding>,
    /// Next entry index of a directory enumeration
    pub enumeration: usize,
    /// The name mask of the directory enumeration, from its first NtQueryDirectoryFile
    pub enumeration_mask: Option<Vec<u8>>,
    /// Cached directory listing for the current enumeration (avoids O(N^2) re-reads)
    pub enumeration_entries: Option<Vec<Entry>>,
    /// Entries the current listing returned so far (for its log line at the end)
    pub enumeration_returned: usize,
}

#[derive(Default)]
pub struct FileSystem {
    disc: Option<Arc<dyn Volume>>,
    /// Lowercase link name → lowercase target (ObCreateSymbolicLink)
    links: HashMap<String, String>,
    /// Open files by their guest object address
    pub open: HashMap<u32, OpenFile>,
    /// Read-only file and directory indices survive the last close.
    indices: HashMap<String, u64>,
    last_index: u64,
    /// The paths the title asked for, with the outcome, for `frey-run` reports
    pub log: FileLog,
    /// Content packages (saves) and their mount roots
    pub content: Content,
    /// Per-run scratch drives. Never enumerate or flush these as saved games.
    caches: [Arc<ContentVolume>; 2],
}

/// Lines of the file request log kept unless every one is asked for (env FREY_FILE_LOG):
/// a long streaming session grew the log without bound
pub const FILE_LOG_KEPT: usize = 4096;

/// The file request log: the latest lines, every save request, and all of them on request
pub struct FileLog {
    lines: std::collections::VecDeque<String>,
    keep_all: bool,
    /// Lines that start with "content " or "write ": saves, reported whole
    pub saves: Vec<String>,
    /// Lines dropped from the front
    pub dropped: u64,
}

impl Default for FileLog {
    fn default() -> Self {
        Self {
            lines: Default::default(),
            keep_all: std::env::var("FREY_FILE_LOG").is_ok(),
            saves: Vec::new(),
            dropped: 0,
        }
    }
}

impl FileLog {
    pub fn push(&mut self, line: String) {
        if line.starts_with("content ") || line.starts_with("write ") {
            self.saves.push(line.clone());
        }
        if !self.keep_all && self.lines.len() >= FILE_LOG_KEPT {
            self.lines.pop_front();
            self.dropped += 1;
        }
        self.lines.push_back(line);
    }

    pub fn len(&self) -> usize {
        self.lines.len()
    }

    /// Lines pushed since the start, the dropped ones included
    pub fn total(&self) -> u64 {
        self.dropped + self.lines.len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &String> + ExactSizeIterator {
        self.lines.iter()
    }
}

/// Where a guest path points.
pub struct Resolved {
    pub volume: Arc<dyn Volume>,
    pub path: String,
    /// The package when the path is in a mounted content package (files may be created)
    pub content: Option<Arc<ContentVolume>>,
}

impl FileSystem {
    pub fn with_disc(disc: Arc<dyn Volume>) -> Self {
        Self {
            disc: Some(disc),
            ..Self::default()
        }
    }

    /// The disc the title was started from
    pub fn disc(&self) -> Option<Arc<dyn Volume>> {
        self.disc.clone()
    }

    /// File IDs are scoped to a volume. Use the shared file for writable
    /// storage, where an old handle can outlive a deletion and recreation.
    /// On disc, aliases and relative opens share the same resolved path.
    pub(crate) fn index_number(&mut self, object: u32) -> Option<u64> {
        let file = self.open.get(&object)?;
        let allocate = || {
            self.last_index += 1;
            self.last_index
        };
        Some(match &file.writable {
            Some(content) => *content.index.get_or_init(allocate),
            None => *self
                .indices
                .entry(normalize(&file.path))
                .or_insert_with(allocate),
        })
    }

    pub fn add_link(&mut self, link: &str, target: &str) {
        let link = normalize(link);
        let link = link
            .strip_prefix(DOS_DEVICES_PREFIX)
            .unwrap_or(&link)
            .to_string();
        self.links.insert(link, normalize(target));
    }

    /// Drops the link `link` (ObDeleteSymbolicLink)
    pub fn remove_link(&mut self, link: &str) {
        let link = normalize(link);
        let link = link.strip_prefix(DOS_DEVICES_PREFIX).unwrap_or(&link);
        self.links.remove(link);
    }

    /// Resolves an absolute guest path (device prefix included).
    pub fn resolve(&self, path: &str) -> Option<Resolved> {
        let mut path = normalize(path);
        if let Some(rest) = path.strip_prefix(DOS_DEVICES_PREFIX) {
            path = rest.to_string();
        }
        // Follow symbolic links on the device part (longest link first)
        let mut links: Vec<_> = self.links.iter().collect();
        links.sort_by_key(|(link, _)| std::cmp::Reverse(link.len()));
        for (link, target) in links {
            if path == *link || path.starts_with(&format!("{link}\\")) {
                path = format!("{target}{}", &path[link.len()..]);
                break;
            }
        }
        for (root, volume) in &self.content.read_only {
            let rest = (path == *root)
                .then_some("")
                .or_else(|| path.strip_prefix(&format!("{root}\\")));
            if let Some(rest) = rest {
                return Some(Resolved {
                    volume: volume.clone(),
                    path: rest.trim_matches('\\').replace('\\', "/"),
                    content: None,
                });
            }
        }
        let (root, rest) = path.split_once('\\').unwrap_or((&path, ""));
        let writable = self.content.mounts.get(root).or_else(|| match root {
            "cache0:" => Some(&self.caches[0]),
            "cache1:" => Some(&self.caches[1]),
            _ => None,
        });
        if let Some(package) = writable {
            return Some(Resolved {
                volume: package.clone(),
                path: rest.trim_matches('\\').replace('\\', "/"),
                content: Some(package.clone()),
            });
        }
        let rest = DISC_ALIASES
            .iter()
            .chain(std::iter::once(&DISC_DEVICE))
            .find_map(|device| {
                (path == *device)
                    .then_some("")
                    .or_else(|| path.strip_prefix(&format!("{device}\\")))
            })?;
        Some(Resolved {
            volume: self.disc.clone()?,
            path: rest.trim_matches('\\').replace('\\', "/"),
            content: None,
        })
    }

    /// Opens a resolved path as a file or directory.
    pub fn open_node(resolved: &Resolved) -> Option<(Node, Option<Entry>)> {
        if resolved.path.is_empty() {
            return Some((Node::Directory, None));
        }
        let entry = resolved.volume.entry(&resolved.path).ok()??;
        if entry.is_directory() {
            Some((Node::Directory, Some(entry)))
        } else {
            let storage = resolved.volume.open(&resolved.path).ok()?;
            Some((Node::File(storage), Some(entry)))
        }
    }
}

/// Lowercase, backslash-separated, without a trailing separator.
fn normalize(path: &str) -> String {
    let lower = path.replace('/', "\\").to_ascii_lowercase();
    lower.trim_end_matches('\\').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_formats::storage::MemoryStorage;
    use frey_formats::volume::folder::FolderVolume;

    fn disc() -> Arc<dyn Volume> {
        let file: Arc<dyn ReadAt> = Arc::new(MemoryStorage::new(b"data".to_vec()));
        Arc::new(FolderVolume::from_files(vec![("NFS/ZDIR.BIN".into(), file)]).unwrap())
    }

    #[test]
    fn scratch_drives_are_writable_and_isolated_per_run() {
        let files = FileSystem::default();
        let cache = files.resolve(r"\??\CACHE1:\").unwrap().content.unwrap();
        cache.create_directory("autosave");
        cache
            .create("autosave/a", false)
            .write_at(0, b"data")
            .unwrap();
        let exists = |fs: &FileSystem, path: &str| {
            FileSystem::open_node(&fs.resolve(path).unwrap()).is_some()
        };
        assert!(exists(&files, "cache1:/autosave/a"));
        assert!(!exists(&files, "cache0:/autosave/a"));
        assert!(!exists(&FileSystem::default(), "cache1:/autosave/a"));
        assert!(files.content.mounts.is_empty());
    }

    #[test]
    fn device_and_alias_paths_reach_the_disc() {
        let files = FileSystem::with_disc(disc());
        for path in [
            "\\Device\\Cdrom0\\NFS\\ZDIR.BIN",
            "game:\\nfs\\zdir.bin",
            "D:\\NFS\\ZDIR.BIN",
            "\\??\\D:\\NFS\\ZDIR.BIN",
        ] {
            let resolved = files.resolve(path).unwrap();
            assert_eq!(resolved.path, "nfs/zdir.bin");
            assert!(matches!(
                FileSystem::open_node(&resolved),
                Some((Node::File(_), _))
            ));
        }
        assert!(files.resolve("cache:\\x").is_none());
    }

    #[test]
    fn symbolic_links_add_aliases() {
        let mut files = FileSystem::with_disc(disc());
        files.add_link("\\??\\media:", "\\Device\\Cdrom0");
        assert_eq!(files.resolve("media:\\NFS").unwrap().path, "nfs");
    }
}
