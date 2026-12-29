// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Profiles, their settings and saves kept on the host between runs.
//!
//! The host names the directory: `set_directory` (the Android app) or env `FREY_PROFILE_DIR`
//! (the command line). Without one nothing is read or written and every run starts with the
//! default profile and no saves, as scripted runs need. Layout under the directory:
//!
//! ```text
//! signed-in                         XUID (16 hex digits) of user 0's profile at the last sign-in
//! <xuid>/gamertag                   the profile's name (UTF-8)
//! <xuid>/settings/<title>.bin       profile settings titles wrote (`SettingValue` records)
//! <xuid>/achievements/<title>       achievements earned: a line each, id and FILETIME (decimal)
//! <xuid>/content/<title>/<type>/<file name>/display-name   the package's name (UTF-16 LE)
//! <xuid>/content/<title>/<type>/<file name>/files/...      its files and directories
//! ```
//!
//! Packages made with nobody signed in go under XUID 0. Names from titles are escaped
//! (`escape`) so no title string reaches outside its directory.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

mod file;
mod publish;
pub use file::StoredFile;

use super::profiles::Profile;

static DIRECTORY: Mutex<Option<PathBuf>> = Mutex::new(None);

/// The directory sessions made from now on keep profiles and saves in (None: env
/// FREY_PROFILE_DIR, else none).
pub fn set_directory(directory: Option<PathBuf>) {
    *DIRECTORY.lock().unwrap_or_else(|p| p.into_inner()) = directory;
}

/// The storage of a session made now: the host's directory, else env FREY_PROFILE_DIR
pub fn from_host() -> Option<Storage> {
    DIRECTORY
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
        .or_else(|| std::env::var_os("FREY_PROFILE_DIR").map(PathBuf::from))
        .map(|root| Storage { root })
}

/// Settings file header: magic and format version
const SETTINGS_MAGIC: [u8; 8] = *b"FREYPS01";
const SIGNED_IN_FILE: &str = "signed-in";
const GAMERTAG_FILE: &str = "gamertag";
const DISPLAY_NAME_FILE: &str = "display-name";
const FILES_DIRECTORY: &str = "files";
/// Suffix of a package being written; renamed over the old one when complete
const PARTIAL_SUFFIX: &str = ".partial";

/// A profile setting a title wrote: its XUSER_DATA type and value (the 8-byte union as the
/// guest stores it, or a binary/string's bytes)
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SettingValue {
    pub data_type: u8,
    pub bytes: Vec<u8>,
}

/// In-memory contents of one settings or achievements file. A failed initial
/// read leaves only this session's changes here until we can merge the rest.
#[derive(Default)]
pub(crate) struct ProfileFile<T> {
    pub values: BTreeMap<u32, T>,
    pub dirty: bool,
    loaded: bool,
}

impl ProfileFile<SettingValue> {
    pub fn load(&mut self, storage: &Storage, xuid: u64, title: u32) -> io::Result<()> {
        if !self.loaded {
            let mut saved = storage.settings(xuid, title)?;
            // A setting written this session supersedes the saved one.
            saved.append(&mut self.values);
            self.values = saved;
            self.loaded = true;
        }
        Ok(())
    }

    pub fn flush(
        &mut self,
        storage: &Storage,
        xuid: u64,
        title: u32,
        log: &mut Vec<String>,
    ) -> io::Result<()> {
        if self.dirty {
            self.load(storage, xuid, title)
                .and_then(|()| storage.save_settings(xuid, title, &self.values))
                .inspect_err(|error| {
                    log.push(format!(
                        "profile settings of {xuid:016X}/{title:08X} not stored: {error}"
                    ))
                })?;
            self.dirty = false;
        }
        Ok(())
    }
}

impl ProfileFile<u64> {
    pub fn load(&mut self, storage: &Storage, xuid: u64, title: u32) -> io::Result<()> {
        if !self.loaded {
            // Re-earning an achievement must preserve its original FILETIME.
            self.values.append(&mut storage.achievements(xuid, title)?);
            self.loaded = true;
        }
        Ok(())
    }

    pub fn flush(
        &mut self,
        storage: &Storage,
        xuid: u64,
        title: u32,
        log: &mut Vec<String>,
    ) -> io::Result<()> {
        if self.dirty {
            self.load(storage, xuid, title)
                .and_then(|()| storage.save_achievements(xuid, title, &self.values))
                .inspect_err(|error| {
                    log.push(format!(
                        "achievements of {xuid:016X}/{title:08X} not stored: {error}"
                    ))
                })?;
            self.dirty = false;
        }
        Ok(())
    }
}

/// Shared snapshots let storage write a package without copying its files.
pub type StoredFiles = Vec<(String, StoredFile)>;

/// A stored package: its content type, file name, display name (UTF-16 units) and files
/// (path with `/`, bytes) and directories
#[derive(Default)]
pub struct StoredPackage {
    pub content_type: u32,
    pub file_name: String,
    pub display_name: Vec<u16>,
    pub files: StoredFiles,
    pub directories: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct Storage {
    root: PathBuf,
}

/// `name` safe as one path component: ASCII letters, digits, `-`, `_` and `.` stay (but not a
/// name of dots only), every other byte becomes `%XX`
fn escape(name: &str) -> String {
    let only_dots = name.bytes().all(|byte| byte == b'.');
    name.bytes()
        .map(|byte| {
            let plain = byte.is_ascii_alphanumeric()
                || matches!(byte, b'-' | b'_')
                || (byte == b'.' && !only_dots);
            if plain {
                (byte as char).to_string()
            } else {
                format!("%{byte:02X}")
            }
        })
        .collect()
}

// Reserve the staging suffix even for a title that names a real slot "save.partial".
// An empty name must also be a component, never the content type directory itself.
fn package_name(name: &str) -> String {
    if name.is_empty() {
        return "%empty".into();
    }
    let escaped = escape(name);
    if escaped.to_ascii_lowercase().ends_with(PARTIAL_SUFFIX) {
        let (base, suffix) = escaped.split_at(escaped.len() - PARTIAL_SUFFIX.len());
        return format!("{base}%2E{}", &suffix[1..]);
    }
    escaped
}

/// `escape` undone; None for a component no escape made
fn unescape(name: &str) -> Option<String> {
    let mut bytes = Vec::with_capacity(name.len());
    let mut rest = name.as_bytes();
    while let Some((&first, tail)) = rest.split_first() {
        if first == b'%' {
            let hex = std::str::from_utf8(tail.get(..2)?).ok()?;
            bytes.push(u8::from_str_radix(hex, 16).ok()?);
            rest = &tail[2..];
        } else {
            bytes.push(first);
            rest = tail;
        }
    }
    String::from_utf8(bytes).ok()
}

/// Writes `bytes` to `path` through a file beside it, so a stop midway leaves the old file
fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let partial = path.with_extension(PARTIAL_SUFFIX.trim_start_matches('.'));
    std::fs::write(&partial, bytes)?;
    std::fs::rename(&partial, path)
}

impl Storage {
    /// The storage in `root` (the app manages its profile through this, no session needed)
    pub fn at(root: PathBuf) -> Self {
        Self { root }
    }

    fn profile_directory(&self, xuid: u64) -> PathBuf {
        self.root.join(format!("{xuid:016X}"))
    }

    fn package_directory(
        &self,
        owner: u64,
        title: u32,
        content_type: u32,
        file_name: &str,
    ) -> PathBuf {
        self.titles_packages(owner, title)
            .join(format!("{content_type:08X}"))
            .join(package_name(file_name))
    }

    fn titles_packages(&self, owner: u64, title: u32) -> PathBuf {
        self.profile_directory(owner)
            .join("content")
            .join(format!("{title:08X}"))
    }

    /// The profile signed in as user 0 at the last sign-in, if one is stored
    pub fn signed_in(&self) -> Option<Profile> {
        let text = std::fs::read_to_string(self.root.join(SIGNED_IN_FILE)).ok()?;
        let xuid = u64::from_str_radix(text.trim(), 16).ok()?;
        let gamertag =
            std::fs::read_to_string(self.profile_directory(xuid).join(GAMERTAG_FILE)).ok()?;
        Some(Profile {
            xuid,
            gamertag: gamertag.trim_end_matches('\n').to_string(),
        })
    }

    /// Stores `profile` and makes it the one signed in at the next start
    pub fn sign_in(&self, profile: &Profile) -> io::Result<()> {
        write_whole(
            &self.profile_directory(profile.xuid).join(GAMERTAG_FILE),
            profile.gamertag.as_bytes(),
        )?;
        write_whole(
            &self.root.join(SIGNED_IN_FILE),
            format!("{:016X}\n", profile.xuid).as_bytes(),
        )
    }

    /// Makes a profile named `gamertag` and signs it in at the next start. Its XUID comes from
    /// the name at creation and stays when the profile is renamed, so its saves stay with it
    pub fn create_profile(&self, gamertag: &str) -> io::Result<Profile> {
        let profile = Profile::local(gamertag.trim());
        if profile.gamertag.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty name"));
        }
        self.sign_in(&profile)?;
        Ok(profile)
    }

    /// Renames the profile signed in at the next start (its XUID and saves stay)
    pub fn rename_profile(&self, gamertag: &str) -> io::Result<Profile> {
        let Some(current) = self.signed_in() else {
            return Err(io::Error::new(io::ErrorKind::NotFound, "no profile"));
        };
        let gamertag: String = gamertag
            .trim()
            .chars()
            .take(super::profiles::GAMERTAG_CAPACITY - 1)
            .collect();
        if gamertag.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty name"));
        }
        let profile = Profile {
            xuid: current.xuid,
            gamertag,
        };
        self.sign_in(&profile)?;
        Ok(profile)
    }

    /// Removes the profile signed in at the next start with its settings and saves
    pub fn delete_profile(&self) -> io::Result<()> {
        let Some(current) = self.signed_in() else {
            return Ok(());
        };
        std::fs::remove_file(self.root.join(SIGNED_IN_FILE))?;
        match std::fs::remove_dir_all(self.profile_directory(current.xuid)) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
            _ => Ok(()),
        }
    }

    fn settings_path(&self, xuid: u64, title: u32) -> PathBuf {
        self.profile_directory(xuid)
            .join("settings")
            .join(format!("{title:08X}.bin"))
    }

    /// A missing file starts empty. Never replace an unreadable file with defaults.
    pub fn settings(&self, xuid: u64, title: u32) -> io::Result<BTreeMap<u32, SettingValue>> {
        match std::fs::read(self.settings_path(xuid, title)) {
            Ok(bytes) => parse_settings(&bytes).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid profile settings")
            }),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(BTreeMap::new()),
            Err(error) => Err(error),
        }
    }

    pub fn save_settings(
        &self,
        xuid: u64,
        title: u32,
        settings: &BTreeMap<u32, SettingValue>,
    ) -> io::Result<()> {
        let mut bytes = SETTINGS_MAGIC.to_vec();
        for (id, value) in settings {
            bytes.extend_from_slice(&id.to_le_bytes());
            bytes.push(value.data_type);
            bytes.extend_from_slice(&(value.bytes.len() as u32).to_le_bytes());
            bytes.extend_from_slice(&value.bytes);
        }
        write_whole(&self.settings_path(xuid, title), &bytes)
    }

    fn achievements_path(&self, xuid: u64, title: u32) -> PathBuf {
        self.profile_directory(xuid)
            .join("achievements")
            .join(format!("{title:08X}"))
    }

    /// The achievements of `title` profile `xuid` earned: id → FILETIME
    pub fn achievements(&self, xuid: u64, title: u32) -> io::Result<BTreeMap<u32, u64>> {
        let text = match std::fs::read_to_string(self.achievements_path(xuid, title)) {
            Ok(text) => text,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
            Err(error) => return Err(error),
        };
        text.lines()
            .map(|line| {
                let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid achievement");
                let (id, time) = line.split_once(' ').ok_or_else(invalid)?;
                Ok((
                    id.parse().map_err(|_| invalid())?,
                    time.parse().map_err(|_| invalid())?,
                ))
            })
            .collect()
    }

    pub fn save_achievements(
        &self,
        xuid: u64,
        title: u32,
        earned: &BTreeMap<u32, u64>,
    ) -> io::Result<()> {
        let text: String = earned
            .iter()
            .map(|(id, time)| format!("{id} {time}\n"))
            .collect();
        write_whole(&self.achievements_path(xuid, title), text.as_bytes())
    }

    /// Every package of `title` stored for `owner` (unreadable ones are left out)
    pub fn packages(&self, owner: u64, title: u32) -> Vec<StoredPackage> {
        let mut packages = Vec::new();
        let Ok(types) = std::fs::read_dir(self.titles_packages(owner, title)) else {
            return packages;
        };
        for type_entry in types.flatten() {
            let Some(content_type) = type_entry
                .file_name()
                .to_str()
                .and_then(|name| u32::from_str_radix(name, 16).ok())
            else {
                continue;
            };
            let Ok(names) = std::fs::read_dir(type_entry.path()) else {
                continue;
            };
            for name_entry in names.flatten() {
                let directory_name = name_entry.file_name();
                let Some(file_name) = directory_name
                    .to_str()
                    .and_then(|name| {
                        let Some(slot) = name.strip_suffix(publish::BACKUP_SUFFIX) else {
                            return Some(name);
                        };
                        if matches!(slot, "" | "." | "..")
                            || type_entry.path().join(slot).try_exists().ok()?
                        {
                            return None;
                        }
                        Some(slot)
                    })
                    .filter(|name| !name.ends_with(PARTIAL_SUFFIX))
                    .and_then(|name| {
                        if name == "%empty" {
                            Some(String::new())
                        } else {
                            unescape(name)
                        }
                    })
                else {
                    continue;
                };
                if let Ok(package) = read_package(&name_entry.path(), content_type, file_name) {
                    packages.push(package);
                }
            }
        }
        packages
    }

    /// Writes `package` for `owner` (replacing the stored one)
    pub fn save_package(&self, owner: u64, title: u32, package: &StoredPackage) -> io::Result<()> {
        let directory =
            self.package_directory(owner, title, package.content_type, &package.file_name);
        let mut staged = directory.as_os_str().to_owned();
        staged.push(PARTIAL_SUFFIX);
        let partial = PathBuf::from(staged);
        if partial.exists() {
            std::fs::remove_dir_all(&partial)?;
        }
        let files = partial.join(FILES_DIRECTORY);
        std::fs::create_dir_all(&files)?;
        let units: Vec<u8> = package
            .display_name
            .iter()
            .flat_map(|unit| unit.to_le_bytes())
            .collect();
        std::fs::write(partial.join(DISPLAY_NAME_FILE), units)?;
        for path in &package.directories {
            std::fs::create_dir_all(host_path(&files, path))?;
        }
        for (path, file) in &package.files {
            let host = host_path(&files, path);
            if let Some(parent) = host.parent() {
                std::fs::create_dir_all(parent)?;
            }
            file.save(&host)?;
        }
        publish::publish(&partial, &directory)
    }

    /// Removes `owner`'s stored package, if there is one
    pub fn delete_package(
        &self,
        owner: u64,
        title: u32,
        content_type: u32,
        file_name: &str,
    ) -> io::Result<()> {
        let directory = self.package_directory(owner, title, content_type, file_name);
        publish::remove_backup(&directory)?;
        match std::fs::remove_dir_all(directory) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
            _ => Ok(()),
        }
    }
}

/// The host path of the package path `path` (`/`-separated) under `files`
fn host_path(files: &Path, path: &str) -> PathBuf {
    path.split('/')
        .filter(|part| !part.is_empty())
        .fold(files.to_path_buf(), |host, part| host.join(escape(part)))
}

fn parse_settings(bytes: &[u8]) -> Option<BTreeMap<u32, SettingValue>> {
    let mut rest = bytes.strip_prefix(&SETTINGS_MAGIC[..])?;
    let mut settings = BTreeMap::new();
    while !rest.is_empty() {
        let id = u32::from_le_bytes(rest.get(..4)?.try_into().ok()?);
        let data_type = *rest.get(4)?;
        let length = u32::from_le_bytes(rest.get(5..9)?.try_into().ok()?) as usize;
        let value = rest.get(9..9 + length)?.to_vec();
        settings.insert(
            id,
            SettingValue {
                data_type,
                bytes: value,
            },
        );
        rest = &rest[9 + length..];
    }
    Some(settings)
}

fn read_package(
    directory: &Path,
    content_type: u32,
    file_name: String,
) -> io::Result<StoredPackage> {
    let units = std::fs::read(directory.join(DISPLAY_NAME_FILE)).unwrap_or_default();
    let display_name = units
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    let mut package = StoredPackage {
        content_type,
        file_name,
        display_name,
        ..StoredPackage::default()
    };
    read_tree(&directory.join(FILES_DIRECTORY), "", &mut package)?;
    Ok(package)
}

/// Adds the files and directories under `host` (package path `prefix`) to `package`
fn read_tree(host: &Path, prefix: &str, package: &mut StoredPackage) -> io::Result<()> {
    for entry in std::fs::read_dir(host)? {
        let entry = entry?;
        let Some(name) = entry.file_name().to_str().and_then(unescape) else {
            continue;
        };
        let path = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        if entry.file_type()?.is_dir() {
            package.directories.push(path.clone());
            read_tree(&entry.path(), &path, package)?;
        } else {
            package.files.push((path, StoredFile::open(&entry.path())?));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_formats::storage::ReadAt;

    /// A fresh directory for one test (removed when it ends)
    pub(super) struct Scratch(pub(super) PathBuf);

    impl Scratch {
        pub(super) fn new(name: &str) -> Self {
            let path = std::env::temp_dir()
                .join(format!("frey-user-storage-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn names_from_titles_stay_one_component() {
        for name in ["SaveGame01", "a/b", "..", ".", "x\\..\\y", "Ünïcode name"] {
            let escaped = escape(name);
            assert!(!escaped.contains('/') && !escaped.contains('\\'));
            assert!(escaped != ".." && escaped != ".");
            assert_eq!(unescape(&escaped).as_deref(), Some(name));
        }
        assert_eq!(escape("Save_01.dat"), "Save_01.dat");
    }

    #[test]
    fn the_signed_in_profile_comes_back() {
        let scratch = Scratch::new("profile");
        let storage = Storage::at(scratch.0.clone());
        assert!(storage.signed_in().is_none());
        let profile = Profile::local("Aydar");
        storage.sign_in(&profile).unwrap();
        let back = storage.signed_in().unwrap();
        assert_eq!((back.xuid, back.gamertag.as_str()), (profile.xuid, "Aydar"));
    }

    #[test]
    fn a_renamed_profile_keeps_its_saves_and_a_deleted_one_loses_them() {
        let scratch = Scratch::new("rename");
        let storage = Storage::at(scratch.0.clone());
        assert!(storage.rename_profile("Nobody").is_err());
        let created = storage.create_profile("  Aydar ").unwrap();
        assert_eq!(created.gamertag, "Aydar");
        storage
            .save_package(
                created.xuid,
                1,
                &StoredPackage {
                    content_type: 1,
                    file_name: "Save".into(),
                    ..StoredPackage::default()
                },
            )
            .unwrap();
        let renamed = storage.rename_profile("Kamaltdinov the Great").unwrap();
        assert_eq!(renamed.xuid, created.xuid);
        assert_eq!(storage.signed_in().unwrap().gamertag, "Kamaltdinov the");
        assert_eq!(storage.packages(created.xuid, 1).len(), 1);
        assert!(storage.rename_profile("   ").is_err());
        storage.delete_profile().unwrap();
        assert!(storage.signed_in().is_none());
        assert!(storage.packages(created.xuid, 1).is_empty());
        storage.delete_profile().unwrap();
    }

    #[test]
    fn settings_round_trip() {
        let scratch = Scratch::new("settings");
        let storage = Storage::at(scratch.0.clone());
        let mut settings = BTreeMap::new();
        settings.insert(
            0x1004_0001,
            SettingValue {
                data_type: 1,
                bytes: vec![0, 0, 0, 7, 0, 0, 0, 0],
            },
        );
        settings.insert(
            0x63E8_3FFF,
            SettingValue {
                data_type: 6,
                bytes: vec![1, 2, 3],
            },
        );
        storage
            .save_settings(0xE000_0000_0000_0001, 0x4D53_0842, &settings)
            .unwrap();
        assert_eq!(
            storage
                .settings(0xE000_0000_0000_0001, 0x4D53_0842)
                .unwrap(),
            settings
        );
        assert!(storage
            .settings(0xE000_0000_0000_0001, 1)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn earned_achievements_round_trip() {
        let scratch = Scratch::new("achievements");
        let storage = Storage::at(scratch.0.clone());
        let earned = BTreeMap::from([(59, 134_000_000_000_000_000), (7, 1)]);
        storage.save_achievements(5, 1, &earned).unwrap();
        assert_eq!(storage.achievements(5, 1).unwrap(), earned);
        assert!(storage.achievements(5, 2).unwrap().is_empty());
        assert!(storage.achievements(6, 1).unwrap().is_empty());
    }

    #[test]
    fn installed_archive_survives_package_replacement_and_deletion() {
        let scratch = Scratch::new("archive");
        let storage = Storage::at(scratch.0.clone());
        let mut package = StoredPackage {
            content_type: 1,
            file_name: "Install".into(),
            ..Default::default()
        };
        storage.save_package(5, 1, &package).unwrap();
        let path = storage
            .package_directory(5, 1, 1, "Install")
            .join(FILES_DIRECTORY)
            .join("data");
        let last = 2 * 1024 * 1024;
        let mut bytes = vec![0; last + 1];
        bytes[last] = 7;
        std::fs::write(&path, &bytes).unwrap();
        package = storage.packages(5, 1).pop().unwrap();
        let old = package.files[0].1.clone();
        assert!(matches!(old, StoredFile::Disk(_)));
        package.files.push(("slot".into(), StoredFile::default()));
        storage.save_package(5, 1, &package).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        storage.delete_package(5, 1, 1, "Install").unwrap();
        assert_eq!(old.read_vec(last as u64, 1).unwrap(), [7]);
        assert!(old.read_vec(last as u64, 2).is_err());
    }

    #[test]
    fn large_files_read_only_the_retained_prefix_on_resize() {
        let scratch = Scratch::new("sparse");
        std::fs::create_dir(&scratch.0).unwrap();
        let path = scratch.0.join("archive");
        let file = std::fs::File::create(&path).unwrap();
        file.set_len(4 * 1024 * 1024 * 1024 + 1).unwrap();
        let data = StoredFile::open(&path).unwrap();
        assert!(matches!(data, StoredFile::Disk(_)));
        assert_eq!(data.read_vec(1 << 32, 1).unwrap(), [0]);
        let mut edited = data.clone();
        file.set_len(3).unwrap();
        assert!(edited.edit(4, |_| panic!()).is_err());
        assert_eq!(edited.len(), data.len());
        edited.edit(3, |bytes| bytes[2] = 7).unwrap();
        assert_eq!(edited.read_vec(0, 3).unwrap(), [0, 0, 7]);
        assert_eq!(data.read_vec(0, 3).unwrap(), [0, 0, 0]);
    }

    #[test]
    fn interrupted_replacement_keeps_one_visible_save() {
        let scratch = Scratch::new("recovery");
        let storage = Storage::at(scratch.0.clone());
        let mut package = StoredPackage {
            file_name: "slot".into(),
            display_name: vec![1],
            ..Default::default()
        };
        storage.save_package(5, 1, &package).unwrap();
        let live = storage.package_directory(5, 1, 0, "slot");
        let backup = live.with_file_name("slot%old");
        std::fs::rename(&live, &backup).unwrap();
        assert_eq!(storage.packages(5, 1)[0].file_name, "slot");
        package.display_name = vec![2];
        storage.save_package(5, 1, &package).unwrap();
        assert!(!backup.exists());
        std::fs::create_dir_all(backup.join(FILES_DIRECTORY)).unwrap();
        std::fs::copy(live.join(DISPLAY_NAME_FILE), backup.join(DISPLAY_NAME_FILE)).unwrap();
        let saves = storage.packages(5, 1);
        assert_eq!(saves.len(), 1);
        assert_eq!(saves[0].display_name, [2]);
        storage.delete_package(5, 1, 0, "slot").unwrap();
        assert!(!backup.exists());
    }

    #[test]
    fn failed_exchange_preserves_the_last_save() {
        let scratch = Scratch::new("exchange");
        let storage = Storage::at(scratch.0.clone());
        let package = StoredPackage {
            file_name: "slot".into(),
            display_name: vec![42],
            ..Default::default()
        };
        storage.save_package(5, 1, &package).unwrap();
        let live = storage.package_directory(5, 1, 0, "slot");
        let staged = live.with_file_name("slot.partial");
        assert!(publish::publish(&staged, &live).is_err());
        assert_eq!(storage.packages(5, 1)[0].display_name, [42]);
    }

    #[test]
    fn staging_cannot_replace_a_different_slot() {
        let scratch = Scratch::new("reserved");
        let storage = Storage::at(scratch.0.clone());
        for name in ["slot.partial", "other.PARTIAL", "", "slot", "slot", "other"] {
            let package = StoredPackage {
                file_name: name.into(),
                ..Default::default()
            };
            storage.save_package(5, 1, &package).unwrap();
        }
        let mut names: Vec<_> = storage
            .packages(5, 1)
            .into_iter()
            .map(|p| p.file_name)
            .collect();
        names.sort();
        assert_eq!(
            names,
            ["", "other", "other.PARTIAL", "slot", "slot.partial"]
        );
    }

    #[test]
    fn packages_round_trip_and_delete() {
        let scratch = Scratch::new("packages");
        let storage = Storage::at(scratch.0.clone());
        let package = StoredPackage {
            content_type: 1,
            file_name: "Save../01".into(),
            display_name: "Глава 1".encode_utf16().collect(),
            files: vec![
                (
                    "Data/Slot 1.sav".into(),
                    StoredFile::Memory(vec![9, 8, 7].into()),
                ),
                ("root.bin".into(), StoredFile::default()),
            ],
            directories: vec!["Data".into(), "Empty".into()],
        };
        storage.save_package(5, 0x4D53_0842, &package).unwrap();
        storage.save_package(5, 0x4D53_0842, &package).unwrap();
        let mut back = storage.packages(5, 0x4D53_0842);
        assert_eq!(back.len(), 1);
        let mut found = back.remove(0);
        found.files.sort_by(|a, b| a.0.cmp(&b.0));
        found.directories.sort();
        assert_eq!(found.content_type, package.content_type);
        assert_eq!(found.file_name, package.file_name);
        assert_eq!(found.display_name, package.display_name);
        assert_eq!(found.directories, package.directories);
        assert_eq!(found.files.len(), 2);
        assert_eq!(found.files[0].0, "Data/Slot 1.sav");
        assert_eq!(found.files[0].1.len(), 3);
        assert_eq!(found.files[0].1.read_vec(0, 3).unwrap(), [9, 8, 7]);
        assert_eq!(found.files[1].0, "root.bin");
        assert!(found.files[1].1.is_empty());
        storage
            .delete_package(5, 0x4D53_0842, 1, "Save../01")
            .unwrap();
        assert!(storage.packages(5, 0x4D53_0842).is_empty());
        storage
            .delete_package(5, 0x4D53_0842, 1, "Save../01")
            .unwrap();
    }
}
