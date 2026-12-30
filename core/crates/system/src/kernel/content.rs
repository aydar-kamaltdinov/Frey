// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Content packages (saves) titles create with XamContentCreate.
//!
//! A title creates or opens a package by its XCONTENT_DATA (content type, file name) and mounts
//! it under a root name of its choice (`save:`); then it writes and reads files there through
//! the ordinary file calls. Packages belong to the profile that made them (XUID 0: nobody
//! signed in). With host storage (`user_storage`) a profile's stored packages are loaded when
//! the title first asks for its content, and a changed package is written back when the title
//! closes or flushes it, on relaunch and on exit. Without it they live for the run only,
//! so scripted runs start with no saves.
//!
//! DLC of the title (`dlc`) belongs to no profile: every user's enumeration lists it, and
//! XamContentCreate mounts it read-only.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::dlc::{Dlc, CONTENT_TYPE_MARKETPLACE};
use super::user_storage::{Storage, StoredFile, StoredFiles, StoredPackage};

use frey_formats::storage::ReadAt;
use frey_formats::volume::{Entry, EntryKind, Volume};
use frey_formats::{Error, Result};

/// A file of a package: its bytes, shared by every handle open on it.
#[derive(Default)]
pub struct ContentFile {
    /// FileInternalInformation follows the file, including after unlink.
    pub(super) index: OnceLock<u64>,
    /// Storage may hold a snapshot during a flush. Only a concurrent change
    /// needs a private copy of the bytes.
    data: Mutex<StoredFile>,
    /// Written since the package was last stored
    changed: AtomicBool,
}

impl ContentFile {
    /// Writes `bytes` at `offset`, growing the file (with zeros) as needed.
    pub fn write_at(&self, offset: u64, bytes: &[u8]) -> Result<()> {
        let start = offset as usize;
        let end = start
            .checked_add(bytes.len())
            .filter(|&end| end <= isize::MAX as usize)
            .ok_or_else(|| Error::malformed("content write too large"))?;
        let mut data = self.data.lock().unwrap();
        let len = data.len();
        let keep = if start == 0 && end as u64 >= len {
            0
        } else {
            len
        };
        data.edit(keep, |data| {
            if start == data.len() {
                data.extend_from_slice(bytes);
            } else {
                if end > data.len() {
                    data.resize(end, 0);
                }
                data[start..end].copy_from_slice(bytes);
            }
        })?;
        self.changed.store(true, Ordering::Relaxed);
        Ok(())
    }

    pub fn truncate(&self) {
        *self.data.lock().unwrap() = StoredFile::default();
        self.changed.store(true, Ordering::Relaxed);
    }

    pub fn set_len(&self, length: u64) -> Result<()> {
        if length == 0 {
            self.truncate();
        } else {
            if length > isize::MAX as u64 {
                return Err(Error::malformed("content length too large"));
            }
            self.data
                .lock()
                .unwrap()
                .edit(length, |data| data.resize(length as usize, 0))?;
            self.changed.store(true, Ordering::Relaxed);
        }
        Ok(())
    }

    fn with_data(data: StoredFile) -> Self {
        Self {
            index: OnceLock::new(),
            data: Mutex::new(data),
            changed: AtomicBool::new(false),
        }
    }
}

impl ReadAt for ContentFile {
    fn len(&self) -> u64 {
        self.data.lock().unwrap().len()
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<()> {
        let data = self.data.lock().unwrap();
        // Release the file lock before blocking on host storage. The kernel
        // may need the length while a read worker is fetching an archive page.
        if let StoredFile::Disk(source) = &*data {
            let source = source.clone();
            drop(data);
            return source.read_at(offset, buffer);
        }
        data.read_at(offset, buffer)
    }
}

/// One package: files and directories by lowercase `/`-separated path (names keep their case).
#[derive(Default)]
pub struct ContentVolume {
    files: Mutex<BTreeMap<String, (String, Arc<ContentFile>)>>,
    /// Lowercase path → the path as made
    directories: Mutex<BTreeMap<String, String>>,
    /// A file or directory made or removed since the package was last stored
    changed: AtomicBool,
}

impl ContentVolume {
    /// The file at `path`, created empty when missing; `truncate` empties an existing one.
    pub fn create(&self, path: &str, truncate: bool) -> Arc<ContentFile> {
        let mut files = self.files.lock().unwrap();
        let (_, file) = files.entry(path.to_ascii_lowercase()).or_insert_with(|| {
            self.changed.store(true, Ordering::Relaxed);
            (path.to_string(), Arc::default())
        });
        if truncate {
            file.truncate();
        }
        file.clone()
    }

    pub fn create_directory(&self, path: &str) {
        self.directories
            .lock()
            .unwrap()
            .insert(path.to_ascii_lowercase(), path.to_string());
        self.changed.store(true, Ordering::Relaxed);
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
        let removed = self.files.lock().unwrap().remove(&path).is_some()
            || self.directories.lock().unwrap().remove(&path).is_some();
        if removed {
            self.changed.store(true, Ordering::Relaxed);
        }
        removed
    }

    pub fn is_empty(&self) -> bool {
        self.files.lock().unwrap().is_empty() && self.directories.lock().unwrap().is_empty()
    }

    fn is_directory(&self, path: &str) -> bool {
        let path = path.to_ascii_lowercase();
        path.is_empty() || self.directories.lock().unwrap().contains_key(&path)
    }

    /// The package made from a stored one (unchanged)
    fn from_stored(stored: StoredPackage) -> Self {
        let files = stored
            .files
            .into_iter()
            .map(|(path, data)| {
                let file = Arc::new(ContentFile::with_data(data));
                (path.to_ascii_lowercase(), (path, file))
            })
            .collect();
        let directories = stored
            .directories
            .into_iter()
            .map(|path| (path.to_ascii_lowercase(), path))
            .collect();
        Self {
            files: Mutex::new(files),
            directories: Mutex::new(directories),
            changed: AtomicBool::new(false),
        }
    }

    /// Whether anything changed since the last `take_changes`
    fn is_changed(&self) -> bool {
        self.changed.load(Ordering::Relaxed)
            || self
                .files
                .lock()
                .unwrap()
                .values()
                .any(|(_, file)| file.changed.load(Ordering::Relaxed))
    }

    /// The files (path as made, bytes) and directories, the changes marked stored
    fn take_changes(&self) -> (StoredFiles, Vec<String>) {
        self.changed.store(false, Ordering::Relaxed);
        let files = self
            .files
            .lock()
            .unwrap()
            .values()
            .map(|(path, file)| {
                file.changed.store(false, Ordering::Relaxed);
                (path.clone(), file.data.lock().unwrap().clone())
            })
            .collect();
        let directories = self.directories.lock().unwrap().values().cloned().collect();
        (files, directories)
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
        for key in self.directories.lock().unwrap().keys() {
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

/// A package by owner (XUID; 0: nobody signed in), content type and lowercase file name
type PackageKey = (u64, u32, String);

/// A package and the names its XCONTENT_DATA gives it
pub struct Package {
    pub volume: Arc<ContentVolume>,
    /// The slot's original spelling, also the name of its directory on the host
    pub file_name: String,
    /// The display name (UTF-16 units, no terminator)
    pub display_name: Vec<u16>,
}

/// Every package of the run and the roots they are mounted at.
#[derive(Default)]
pub struct Content {
    packages: BTreeMap<PackageKey, Package>,
    /// Lowercase root (`save:`) → mounted package
    pub mounts: BTreeMap<String, Arc<ContentVolume>>,
    /// Lowercase root → the key of the package mounted there (stored when it closes)
    mounted: BTreeMap<String, PackageKey>,
    /// Lowercase root → a read-only package from the disc (XamContentOpenFile)
    pub read_only: BTreeMap<String, Arc<dyn Volume>>,
    /// Where packages are kept between runs (None: for the run only)
    pub storage: Option<Storage>,
    /// The title the packages are the title's own (its id names the storage directory)
    pub title: u32,
    /// Owners whose stored packages are loaded
    loaded: BTreeSet<u64>,
    /// Failures to store or load, for the kernel's log (`take_problems`)
    problems: Vec<String>,
    /// Content enumerations by their object's address: the items not yet returned (content
    /// type, file name, display name) and how many one XamEnumerate returns at most
    pub enumerations: BTreeMap<u32, (Vec<(u32, String, Vec<u16>)>, u32)>,
    /// The title's DLC packages (`kernel::dlc`), read-only
    pub dlc: Vec<Dlc>,
    /// Package thumbnails the title set (XamContentSetThumbnail) by owner and lowercase file
    /// name, for the run only: the host storage keeps no pictures
    pub thumbnails: BTreeMap<(u64, String), Vec<u8>>,
}

/// The packages a title made, handed to the executable it starts in its place
/// (XamLoaderLaunchTitle): the console keeps them on its hard drive, and without host storage
/// they live only in the run. Far Cry 4's installer copies its data into a package the game
/// then looks for
pub struct KeptPackages {
    title: u32,
    loaded: BTreeSet<u64>,
    packages: BTreeMap<PackageKey, Package>,
}

impl Content {
    /// Save before transferring ownership. The next executable might not load
    /// or may belong to another title. On failure the outgoing title keeps
    /// the whole catalogue so it can retry without reading stale files.
    pub fn keep(&mut self) -> std::io::Result<KeptPackages> {
        self.flush_all()?;
        Ok(KeptPackages {
            title: self.title,
            loaded: std::mem::take(&mut self.loaded),
            packages: std::mem::take(&mut self.packages),
        })
    }

    /// Takes the packages an executable of the same title made (`keep`); another title's are
    /// not its own and are dropped
    pub fn adopt(&mut self, kept: KeptPackages) {
        if kept.title != self.title {
            return;
        }
        // The owner's entire catalogue moved with the packages. Reopening it
        // would read installed files again just to discard the duplicate data.
        self.loaded.extend(kept.loaded);
        for (key, package) in kept.packages {
            self.packages.entry(key).or_insert(package);
        }
    }

    /// Loads `owner`'s stored packages the first time they are asked for
    fn load(&mut self, owner: u64) {
        if !self.loaded.insert(owner) {
            return;
        }
        let Some(storage) = &self.storage else {
            return;
        };
        for stored in storage.packages(owner, self.title) {
            let key = (
                owner,
                stored.content_type,
                stored.file_name.to_ascii_lowercase(),
            );
            let file_name = stored.file_name.clone();
            let display_name = stored.display_name.clone();
            self.packages.entry(key).or_insert_with(|| Package {
                volume: Arc::new(ContentVolume::from_stored(stored)),
                file_name,
                display_name,
            });
        }
    }

    pub fn package(
        &mut self,
        owner: u64,
        content_type: u32,
        name: &str,
    ) -> Option<Arc<ContentVolume>> {
        self.load(owner);
        self.packages
            .get(&(owner, content_type, name.to_ascii_lowercase()))
            .map(|package| package.volume.clone())
    }

    /// Creates the package, empty (replacing an existing one).
    pub fn create(
        &mut self,
        owner: u64,
        content_type: u32,
        name: &str,
        display_name: Vec<u16>,
    ) -> Arc<ContentVolume> {
        self.load(owner);
        let volume = Arc::new(ContentVolume {
            changed: AtomicBool::new(true),
            ..ContentVolume::default()
        });
        // The guest ignores case. Keep the same directory on case-sensitive hosts
        // when a title replaces a slot under a different spelling.
        let key = (owner, content_type, name.to_ascii_lowercase());
        let file_name = self
            .packages
            .get(&key)
            .map_or_else(|| name.to_owned(), |slot| slot.file_name.clone());
        self.packages.insert(
            key,
            Package {
                volume: volume.clone(),
                file_name,
                display_name,
            },
        );
        volume
    }

    /// Mounts `owner`'s package at `root`
    pub fn mount(&mut self, root: &str, owner: u64, content_type: u32, name: &str) -> bool {
        let key = (owner, content_type, name.to_ascii_lowercase());
        let Some(package) = self.packages.get(&key) else {
            return false;
        };
        let root = mount_key(root);
        self.mounts.insert(root.clone(), package.volume.clone());
        self.mounted.insert(root, key);
        true
    }

    /// Unmounts `root`, storing its package when it changed; false when nothing was mounted
    /// there.
    pub fn unmount(&mut self, root: &str) -> std::io::Result<bool> {
        let key = mount_key(root);
        self.flush(root)?;
        self.mounted.remove(&key);
        Ok(self.mounts.remove(&key).is_some() | self.read_only.remove(&key).is_some())
    }

    /// Stores the package mounted at `root` when it changed (XamContentFlush, close)
    pub fn flush(&mut self, root: &str) -> std::io::Result<()> {
        if let Some(key) = self.mounted.get(&mount_key(root)).cloned() {
            self.store(&key)?;
        }
        Ok(())
    }

    /// Attempt every package, returning the first error and logging all of them.
    pub fn flush_all(&mut self) -> std::io::Result<()> {
        if self.storage.is_none() {
            return Ok(());
        }
        let mut result = Ok(());
        let keys: Vec<PackageKey> = self.packages.keys().cloned().collect();
        for key in keys {
            result = result.and(self.store(&key));
        }
        result
    }

    fn store(&mut self, key: &PackageKey) -> std::io::Result<()> {
        let (Some(storage), Some(package)) = (&self.storage, self.packages.get(key)) else {
            return Ok(());
        };
        if !package.volume.is_changed() {
            return Ok(());
        }
        let (files, directories) = package.volume.take_changes();
        let stored = StoredPackage {
            content_type: key.1,
            file_name: package.file_name.clone(),
            display_name: package.display_name.clone(),
            files,
            directories,
        };
        if let Err(error) = storage.save_package(key.0, self.title, &stored) {
            package.volume.changed.store(true, Ordering::Relaxed);
            self.problems.push(format!(
                "content: package {:?} of {:016X} not stored: {error}",
                package.file_name, key.0
            ));
            return Err(error);
        }
        Ok(())
    }

    /// Remove the stored copy first so a failed delete leaves the package
    /// available for retry. An existing mount keeps its volume on success.
    pub fn delete(&mut self, owner: u64, content_type: u32, name: &str) -> std::io::Result<bool> {
        self.load(owner);
        let key = (owner, content_type, name.to_ascii_lowercase());
        let Some(package) = self.packages.get(&key) else {
            return Ok(false);
        };
        if let Some(storage) = &self.storage {
            if let Err(error) =
                storage.delete_package(owner, self.title, content_type, &package.file_name)
            {
                self.problems.push(format!(
                    "content: stored package {:?} of {owner:016X} not removed: {error}",
                    package.file_name
                ));
                return Err(error);
            }
        }
        self.packages.remove(&key);
        Ok(true)
    }

    /// The DLC package named `name` (any case), if the title has one
    pub fn dlc(&self, name: &str) -> Option<&Dlc> {
        self.dlc
            .iter()
            .find(|dlc| dlc.file_name.eq_ignore_ascii_case(name))
    }

    /// `owner`'s packages of `content_type` (every type for 0), in name order, then the title's
    /// DLC (every owner's) when that type is asked for: (content type, file name, display name),
    /// for enumerations
    pub fn list(&mut self, owner: u64, content_type: u32) -> Vec<(u32, String, Vec<u16>)> {
        self.load(owner);
        let wants_dlc = content_type == 0 || content_type == CONTENT_TYPE_MARKETPLACE;
        let dlc = self.dlc.iter().filter(|_| wants_dlc).map(|dlc| {
            (
                CONTENT_TYPE_MARKETPLACE,
                dlc.file_name.clone(),
                dlc.display_name.clone(),
            )
        });
        let saved: Vec<_> = self
            .packages
            .iter()
            .filter(|((key_owner, key_type, _), _)| {
                *key_owner == owner && (content_type == 0 || *key_type == content_type)
            })
            .map(|((_, key_type, _), package)| {
                (
                    *key_type,
                    package.file_name.clone(),
                    package.display_name.clone(),
                )
            })
            .collect();
        saved.into_iter().chain(dlc).collect()
    }

    /// Failures to store packages since the last call
    pub fn take_problems(&mut self) -> Vec<String> {
        std::mem::take(&mut self.problems)
    }
}

impl Drop for Content {
    fn drop(&mut self) {
        let _ = self.flush_all();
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
        file.write_at(4, &[1, 2, 3]).unwrap();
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

    #[test]
    fn flush_shares_the_file_until_the_next_write() {
        let volume = ContentVolume::default();
        let file = volume.create("data", false);
        file.write_at(0, &[1, 2]).unwrap();
        file.write_at(2, &[3]).unwrap();
        let (files, _) = volume.take_changes();
        let StoredFile::Memory(snapshot) = &files[0].1 else {
            panic!()
        };
        assert!(
            matches!(&*file.data.lock().unwrap(), StoredFile::Memory(bytes) if Arc::ptr_eq(snapshot, bytes))
        );
        file.write_at(1, &[4]).unwrap();
        file.write_at(4, &[5]).unwrap();
        assert_eq!(snapshot.as_slice(), [1, 2, 3]);
        let mut bytes = [0; 5];
        file.read_at(0, &mut bytes).unwrap();
        assert_eq!(bytes, [1, 4, 3, 0, 5]);
        assert!(volume.is_changed());
    }

    const TITLE: u32 = 0x4D53_0842;
    const PLAYER: u64 = 0xE000_0000_0000_0042;

    fn scratch(name: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("frey-content-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        path
    }

    fn stored_content(root: &std::path::Path) -> Content {
        let mut content = Content::default();
        content.storage = Some(Storage::at(root.to_path_buf()));
        content.title = TITLE;
        content
    }

    #[test]
    fn archive_edits_are_private_and_truncation_needs_no_host_read() {
        use frey_formats::storage::FileStorage;

        let path = scratch("archive");
        std::fs::write(&path, [1, 2, 3]).unwrap();
        let source = StoredFile::Disk(Arc::new(FileStorage::open(&path).unwrap()));
        let file = ContentFile::with_data(source.clone());
        file.write_at(1, &[4]).unwrap();
        file.set_len(5).unwrap();
        assert_eq!(file.read_vec(0, 5).unwrap(), [1, 4, 3, 0, 0]);
        assert_eq!(source.read_vec(0, 3).unwrap(), [1, 2, 3]);

        let file = ContentFile::with_data(source);
        std::fs::write(&path, []).unwrap();
        assert!(file.write_at(1, &[8]).is_err());
        assert!(!file.changed.load(Ordering::Relaxed));
        file.truncate();
        file.write_at(0, &[9]).unwrap();
        assert_eq!(file.read_vec(0, 1).unwrap(), [9]);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn relaunch_keeps_loaded_owners_only_for_the_same_title() {
        let mut installer = Content::default();
        installer.title = TITLE;
        let package = installer.create(0, 1, "Install", vec![]);
        package.create("sentinel", false);
        installer.mount("install", 0, 1, "Install");

        let mut game = Content::default();
        game.title = TITLE;
        game.adopt(installer.keep().unwrap());
        assert!(game.loaded.contains(&0));
        assert!(!game.loaded.contains(&PLAYER));
        assert!(game.mounts.is_empty());
        assert!(Arc::ptr_eq(
            &game.package(0, 1, "install").unwrap(),
            &package
        ));

        let mut other = Content::default();
        other.title = TITLE + 1;
        other.adopt(game.keep().unwrap());
        assert!(other.loaded.is_empty());
        assert!(other.package(0, 1, "Install").is_none());
    }

    #[test]
    fn relaunch_into_another_title_saves_the_original_titles_files() {
        let root = scratch("relaunch-other");
        let mut original = stored_content(&root);
        let volume = original.create(PLAYER, 1, "Slot", vec![]);
        volume.create("data", false).write_at(0, &[17]).unwrap();
        let mut other = stored_content(&root);
        other.title = TITLE + 1;
        other.adopt(original.keep().unwrap());
        assert!(other.package(PLAYER, 1, "Slot").is_none());
        let saved = stored_content(&root).package(PLAYER, 1, "Slot").unwrap();
        assert_eq!(saved.file("data").unwrap().read_vec(0, 1).unwrap(), [17]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn packages_belong_to_their_owner() {
        let mut content = Content::default();
        content.create(PLAYER, 1, "Save01", "Slot".encode_utf16().collect());
        assert!(content.package(PLAYER, 1, "SAVE01").is_some());
        assert!(content.package(0, 1, "Save01").is_none());
        assert_eq!(content.list(PLAYER, 1).len(), 1);
        assert_eq!(content.list(PLAYER, 0).len(), 1);
        assert!(content.list(PLAYER, 2).is_empty());
        assert!(content.list(0, 1).is_empty());
        assert!(!content.delete(0, 1, "Save01").unwrap());
        assert!(content.delete(PLAYER, 1, "save01").unwrap());
        assert!(content.list(PLAYER, 1).is_empty());
    }

    #[test]
    fn dlc_is_listed_for_every_user_with_its_type() {
        let mut content = Content::default();
        content.create(PLAYER, 1, "Save01", Vec::new());
        content.dlc.push(Dlc {
            file_name: "Map Pack".into(),
            display_name: "Карты".encode_utf16().collect(),
            license_mask: 1,
            volume: Arc::new(ContentVolume::default()),
        });
        let every = content.list(PLAYER, 0);
        assert_eq!(every.len(), 2);
        assert_eq!(every[1].0, CONTENT_TYPE_MARKETPLACE);
        assert_eq!(content.list(0, CONTENT_TYPE_MARKETPLACE).len(), 1);
        assert!(content.list(PLAYER, 1).iter().all(|item| item.0 == 1));
        assert!(content.dlc("map pack").is_some());
        assert!(!content
            .delete(PLAYER, CONTENT_TYPE_MARKETPLACE, "Map Pack")
            .unwrap());
    }

    #[test]
    fn a_closed_package_comes_back_in_the_next_run() {
        let root = scratch("next-run");
        {
            let mut content = stored_content(&root);
            content.create(PLAYER, 1, "Save01", "Глава 1".encode_utf16().collect());
            assert!(content.mount("save", PLAYER, 1, "Save01"));
            let package = content.mounts["save:"].clone();
            package.create_directory("Data");
            package
                .create("Data/Slot.sav", false)
                .write_at(0, &[1, 2, 3])
                .unwrap();
            assert!(content.unmount("save:").unwrap());
        }
        let mut content = stored_content(&root);
        let listed = content.list(PLAYER, 1);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].1, "Save01");
        assert_eq!(String::from_utf16(&listed[0].2).unwrap(), "Глава 1");
        let package = content.package(PLAYER, 1, "save01").unwrap();
        let mut bytes = [0; 3];
        package
            .open("data/slot.sav")
            .unwrap()
            .read_at(0, &mut bytes)
            .unwrap();
        assert_eq!(bytes, [1, 2, 3]);
        assert!(package.read_dir("Data").is_ok());
        assert!(!package.is_changed());
        // A delete removes the stored copy too
        assert!(content.delete(PLAYER, 1, "Save01").unwrap());
        drop(content);
        assert!(stored_content(&root).list(PLAYER, 1).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn replacing_a_slot_with_different_case_keeps_one_stored_package() {
        let root = scratch("replace-case");
        {
            let mut content = stored_content(&root);
            let old = content.create(PLAYER, 1, "Slot", vec![]);
            old.create("old", false);
            content.flush_all().unwrap();
        }
        {
            let mut content = stored_content(&root);
            let display: Vec<u16> = "New game".encode_utf16().collect();
            let new = content.create(PLAYER, 1, "slot", display.clone());
            new.create("data", false).write_at(0, &[42]).unwrap();
            content.flush_all().unwrap();
            // Inspect storage before the case-insensitive catalogue can merge duplicates.
            let stored = Storage::at(root.clone()).packages(PLAYER, TITLE);
            assert_eq!(stored.len(), 1);
            assert_eq!(stored[0].file_name, "Slot");
            assert_eq!(content.list(PLAYER, 1), [(1, "Slot".into(), display)]);
        }
        let mut content = stored_content(&root);
        let saved = content.package(PLAYER, 1, "SLOT").unwrap();
        assert!(saved.file("old").is_none());
        assert_eq!(saved.file("data").unwrap().read_vec(0, 1).unwrap(), [42]);
        assert!(content.delete(PLAYER, 1, "slot").unwrap());
        assert!(stored_content(&root).list(PLAYER, 1).is_empty());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn failed_delete_preserves_the_catalogue_and_unflushed_edits() {
        let root = scratch("delete-retry");
        let live = root.join("live");
        let offline = root.join("offline");
        let mut content = stored_content(&live);
        let volume = content.create(PLAYER, 1, "Slot", vec![]);
        let file = volume.create("data", false);
        file.write_at(0, &[1]).unwrap();
        content.flush_all().unwrap();
        file.write_at(0, &[2]).unwrap();

        // Make the storage path inaccessible even to a privileged test runner.
        std::fs::rename(&live, &offline).unwrap();
        std::fs::write(&live, b"not a directory").unwrap();
        assert!(content.delete(PLAYER, 1, "slot").is_err());
        assert_eq!(content.take_problems().len(), 1);
        assert_eq!(content.list(PLAYER, 1).len(), 1);
        assert!(Arc::ptr_eq(
            &content.package(PLAYER, 1, "Slot").unwrap(),
            &volume
        ));
        assert!(volume.is_changed());

        std::fs::remove_file(&live).unwrap();
        std::fs::rename(offline, &live).unwrap();
        content.flush_all().unwrap();
        let saved = stored_content(&live).package(PLAYER, 1, "Slot").unwrap();
        assert_eq!(saved.file("data").unwrap().read_vec(0, 1).unwrap(), [2]);
        assert!(content.delete(PLAYER, 1, "slot").unwrap());
        assert!(stored_content(&live).list(PLAYER, 1).is_empty());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_failed_flush_keeps_the_package_dirty_for_retry() {
        let root = scratch("retry");
        std::fs::write(&root, b"not a directory").unwrap();
        let mut content = stored_content(&root);
        let volume = content.create(PLAYER, 1, "Save", vec![]);
        volume.create("slot", false).write_at(0, &[42]).unwrap();
        assert!(content.mount("save", PLAYER, 1, "Save"));
        assert!(content.flush("save").is_err());
        assert!(!content.take_problems().is_empty());
        assert!(volume.is_changed());

        std::fs::remove_file(&root).unwrap();
        content.flush("save").unwrap();
        assert!(content.take_problems().is_empty());
        assert!(!volume.is_changed());
        assert!(stored_content(&root).package(PLAYER, 1, "Save").is_some());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn only_changed_packages_are_written() {
        let root = scratch("changed");
        let mut content = stored_content(&root);
        content.create(PLAYER, 1, "Save01", Vec::new());
        content.mount("save", PLAYER, 1, "Save01");
        content.flush("save").unwrap();
        let directory = root.join(format!("{PLAYER:016X}/content/{TITLE:08X}/00000001/Save01"));
        assert!(directory.exists());
        std::fs::remove_dir_all(&directory).unwrap();
        content.flush("save").unwrap();
        assert!(
            !directory.exists(),
            "an unchanged package is not written again"
        );
        content.mounts["save:"]
            .create("a.bin", false)
            .write_at(0, &[7])
            .unwrap();
        content.flush("save").unwrap();
        assert!(directory.join("files/a.bin").exists());
        drop(content);
        let _ = std::fs::remove_dir_all(&root);
    }
}
