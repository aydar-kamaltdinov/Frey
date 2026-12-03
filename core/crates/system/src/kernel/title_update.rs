// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Title updates: packages of content type 000B0000 for the running title. One is applied as
//! the title starts: its `default.xexp` patches the executable
//! (`frey_formats::xex::patch`), and its files are the device `update:`.
//!
//! The packages come with the DLC (`dlc::from_host`: the app's library lists a game's
//! updates among its DLC; on the command line env `FREY_DLC`). Of the title's updates that
//! apply to the executable's version the one making the highest version is taken. An update
//! without `default.xexp` only brings files and has its package's version. Every update left
//! out is named in the log with the reason.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use frey_formats::storage::{FileStorage, ReadAt};
use frey_formats::volume::stfs::StfsVolume;
use frey_formats::volume::Volume;
use frey_formats::xcontent::{self, ContentKind, VolumeDescriptor, XContentHeader};
use frey_formats::xex::header::ExecutionInfo;
use frey_formats::xex::patch::DeltaPatch;
use frey_formats::xex::Xex;

use super::dlc;

/// The device the update's files are on
pub const DEVICE: &str = "update:";
const PATCH_FILE: &str = "default.xexp";

/// The title update a title starts with
pub struct TitleUpdate {
    /// The executable the update makes of the title's (None: the update only brings files)
    pub executable: Option<Xex>,
    /// The update's files
    pub volume: Arc<dyn Volume>,
}

/// A title update package of the title that applies to its executable
struct Candidate {
    file_name: String,
    display_name: String,
    /// The executable's version with the update applied
    version: u32,
    patch: Option<Xex>,
    volume: Arc<dyn Volume>,
}

/// The update among `paths` (package files, or directories of them) for the title of
/// `base`, applied to it, and the log lines of the choice
pub fn apply(paths: &[PathBuf], base: &Xex) -> (Option<TitleUpdate>, Vec<String>) {
    let mut log = Vec::new();
    let Ok(Some(title)) = base.execution_info() else {
        return (None, log);
    };
    let Some(update) = newest(paths, &title, &mut log) else {
        return (None, log);
    };
    let name = format!("{:?} \"{}\"", update.file_name, update.display_name);
    let executable = match update.patch.as_ref().map(|patch| base.apply_patch(patch)) {
        Some(Err(error)) => {
            log.push(format!("title update: {name} not applied: {error}"));
            return (None, log);
        }
        Some(Ok(executable)) => Some(executable),
        None => None,
    };
    log.push(format!(
        "title update: {name} applied, version {:08X} -> {:08X}, files on {DEVICE}{}",
        title.version,
        update.version,
        if executable.is_some() {
            ""
        } else {
            " (no executable patch)"
        }
    ));
    let update = TitleUpdate {
        executable,
        volume: update.volume,
    };
    (Some(update), log)
}

/// The title's update of the highest version among `paths`; the others go to the log
fn newest(paths: &[PathBuf], title: &ExecutionInfo, log: &mut Vec<String>) -> Option<Candidate> {
    let mut newest: Option<Candidate> = None;
    for file in package_files(paths) {
        let candidate = match open(&file, title) {
            Ok(Some(candidate)) => candidate,
            Ok(None) => continue,
            Err(reason) => {
                log.push(format!(
                    "title update: {} left out: {reason}",
                    file.display()
                ));
                continue;
            }
        };
        let (kept, older) = match newest.take() {
            None => {
                newest = Some(candidate);
                continue;
            }
            Some(other) if other.version >= candidate.version => (other, candidate),
            Some(other) => (candidate, other),
        };
        log.push(format!(
            "title update: {:?} left out: version {:08X}, another makes {:08X}",
            older.file_name, older.version, kept.version
        ));
        newest = Some(kept);
    }
    newest
}

/// The files of `paths`, a directory standing for the files directly in it (one that does
/// not read is named in the DLC's log, which walks the same paths)
fn package_files(paths: &[PathBuf]) -> Vec<PathBuf> {
    paths
        .iter()
        .flat_map(|path| match path.is_dir() {
            true => dlc::package_files(path).unwrap_or_default(),
            false => vec![path.clone()],
        })
        .collect()
}

/// The package at `path` when it is a title update of `title`'s title (None: it is something
/// else), or why the update does not serve
fn open(path: &Path, title: &ExecutionInfo) -> Result<Option<Candidate>, String> {
    let storage = FileStorage::open(path).map_err(|error| error.to_string())?;
    let magic = storage.read_vec(0, 4).map_err(|error| error.to_string())?;
    if xcontent::signature(&magic).is_none() {
        return Ok(None);
    }
    let header = XContentHeader::read(&storage).map_err(|error| error.to_string())?;
    if header.kind != ContentKind::TitleUpdate || header.title_id != title.title_id {
        return Ok(None);
    }
    let VolumeDescriptor::Stfs(descriptor) = header.descriptor else {
        return Err("not an STFS package".into());
    };
    let storage: Arc<dyn ReadAt> = Arc::new(storage);
    let volume = StfsVolume::open(storage, header.header_size, descriptor)
        .map_err(|error| format!("file system not read: {error}"))?;
    let patch = match volume.open(PATCH_FILE) {
        Ok(file) => Some(Xex::read(file.as_ref()).map_err(|error| error.to_string())?),
        Err(frey_formats::Error::NotFound(_)) => None,
        Err(error) => return Err(format!("{PATCH_FILE} not read: {error}")),
    };
    let version = match &patch {
        Some(patch) => {
            let delta = DeltaPatch::parse(patch).map_err(|error| error.to_string())?;
            if !delta.applies_to(title.version) {
                return Err(format!(
                    "for version {:08X}, the executable is {:08X}",
                    delta.source_version, title.version
                ));
            }
            delta.target_version
        }
        None => header.version,
    };
    Ok(Some(Candidate {
        file_name: path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default(),
        display_name: header.display_name,
        version,
        patch,
        volume: Arc::new(volume),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_that_are_not_updates_are_passed_by() {
        let directory = std::env::temp_dir().join(format!("frey-tu-test-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("readme.txt"), b"not a package").unwrap();
        let title = ExecutionInfo {
            media_id: 0,
            version: 0,
            base_version: 0,
            title_id: 0x4D53_0001,
            platform: 0,
            executable_type: 0,
            disc_number: 0,
            disc_count: 0,
            savegame_id: 0,
        };
        let mut log = Vec::new();
        assert!(newest(&[directory.clone()], &title, &mut log).is_none());
        assert!(log.is_empty(), "{log:?}");
        std::fs::remove_dir_all(&directory).unwrap();
    }
}
