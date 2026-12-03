// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Downloadable content (DLC): marketplace packages (CON/LIVE/PIRS, content type 2) the player
//! has for the running title, offered to it read-only as a console offers what is installed on
//! its hard drive.
//!
//! The host names the packages: `set_paths` (the Android app, the DLC its library scan found
//! for the game) or env `FREY_DLC` (the command line: paths separated as in PATH). A path is a
//! package file or a directory whose files (one level, no deeper) are tried as packages. A
//! session takes the packages of its own title (`open_for_title`); every other file is named in
//! the log with the reason it was left out. The same paths carry the title's updates
//! (`title_update`).
//!
//! Titles find their DLC with XamContentCreateEnumerator (type 2 or 0) and mount one with
//! XamContentCreate by the XCONTENT_DATA the enumeration gave: the file name is the package's
//! host file name.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use frey_formats::storage::{FileStorage, ReadAt};
use frey_formats::volume::stfs::StfsVolume;
use frey_formats::volume::Volume;
use frey_formats::xcontent::{self, ContentKind, VolumeDescriptor, XContentHeader};

/// XCONTENTTYPE_MARKETPLACE: the content type titles enumerate their DLC by
pub const CONTENT_TYPE_MARKETPLACE: u32 = 0x0000_0002;
/// XCONTENT_DATA holds the file name in CHAR[42]; a name of all 42 has no terminator (console
/// DLC names are 42: 40 hex digits of the content id and two more)
pub const FILE_NAME_LIMIT: usize = 42;
/// The license bits reported for a package whose header has no used license slot: every
/// feature it may gate (the package is installed, so it is the player's)
const LICENSE_ALL: u32 = 0xFFFF_FFFF;
const ENV_PATHS: &str = "FREY_DLC";

static PATHS: Mutex<Option<Vec<PathBuf>>> = Mutex::new(None);

/// The packages (or directories of them) sessions made from now on offer (None: env FREY_DLC,
/// else none).
pub fn set_paths(paths: Option<Vec<PathBuf>>) {
    *PATHS.lock().unwrap_or_else(|p| p.into_inner()) = paths;
}

/// The paths a session made now takes: the host's, else env FREY_DLC
pub fn from_host() -> Vec<PathBuf> {
    let set = PATHS.lock().unwrap_or_else(|p| p.into_inner()).clone();
    set.unwrap_or_else(|| {
        std::env::var_os(ENV_PATHS)
            .map(|value| std::env::split_paths(&value).collect())
            .unwrap_or_default()
    })
}

/// One DLC package of the running title
pub struct Dlc {
    /// The XCONTENT_DATA file name: the host file name (at most 42 bytes)
    pub file_name: String,
    /// The package's display name (UTF-16 units, no terminator)
    pub display_name: Vec<u16>,
    /// The license bits XamContentCreate reports for it
    pub license_mask: u32,
    /// Its file system, read-only
    pub volume: Arc<dyn Volume>,
}

/// The DLC of `title` among `paths`, and a log line for every package taken and every file
/// left out (with the reason)
pub fn open_for_title(paths: &[PathBuf], title: u32) -> (Vec<Dlc>, Vec<String>) {
    let mut found = Vec::new();
    let mut log = Vec::new();
    for path in paths {
        if path.is_dir() {
            match package_files(path) {
                Ok(files) => {
                    for file in files {
                        take(&file, title, &mut found, &mut log);
                    }
                }
                Err(error) => log.push(format!("dlc: {} not read: {error}", path.display())),
            }
        } else {
            take(path, title, &mut found, &mut log);
        }
    }
    (found, log)
}

/// The files directly in `directory`, in name order
pub(super) fn package_files(directory: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(directory)?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
        .collect();
    files.sort();
    Ok(files)
}

/// Opens the package at `path` and keeps it when it is DLC of `title` with a name of its own
fn take(path: &Path, title: u32, found: &mut Vec<Dlc>, log: &mut Vec<String>) {
    match open(path, title) {
        Ok(dlc)
            if found
                .iter()
                .any(|other| other.file_name.eq_ignore_ascii_case(&dlc.file_name)) =>
        {
            log.push(format!(
                "dlc: {} left out: another package has the name {:?}",
                path.display(),
                dlc.file_name
            ));
        }
        Ok(dlc) => {
            log.push(format!(
                "dlc: {:?} \"{}\" offered to the title, license {:08X}",
                dlc.file_name,
                String::from_utf16_lossy(&dlc.display_name),
                dlc.license_mask
            ));
            found.push(dlc);
        }
        Err(reason) => log.push(format!("dlc: {} left out: {reason}", path.display())),
    }
}

/// The DLC package at `path`, or why it is not one for `title`
fn open(path: &Path, title: u32) -> Result<Dlc, String> {
    let storage = FileStorage::open(path).map_err(|error| error.to_string())?;
    let magic = storage.read_vec(0, 4).map_err(|error| error.to_string())?;
    if xcontent::signature(&magic).is_none() {
        return Err("not a CON/LIVE/PIRS package".into());
    }
    let header = XContentHeader::read(&storage).map_err(|error| error.to_string())?;
    if header.kind == ContentKind::TitleUpdate {
        return Err("a title update (`title_update` takes those)".into());
    }
    if header.kind != ContentKind::Marketplace {
        return Err(format!(
            "content type {:08X}, not DLC ({CONTENT_TYPE_MARKETPLACE:08X})",
            header.content_type
        ));
    }
    if header.title_id != title {
        return Err(format!(
            "DLC of title {:08X}, the game is {title:08X}",
            header.title_id
        ));
    }
    let VolumeDescriptor::Stfs(descriptor) = header.descriptor else {
        return Err("not an STFS package".into());
    };
    let file_name = file_name(path)?;
    let storage: Arc<dyn ReadAt> = Arc::new(storage);
    let volume = StfsVolume::open(storage, header.header_size, descriptor)
        .map_err(|error| format!("file system not read: {error}"))?;
    let license_mask = match header.license_mask() {
        0 => LICENSE_ALL,
        mask => mask,
    };
    Ok(Dlc {
        file_name,
        display_name: header.display_name.encode_utf16().collect(),
        license_mask,
        volume: Arc::new(volume),
    })
}

/// The host file name as an XCONTENT_DATA file name: ASCII and short enough, else refused
fn file_name(path: &Path) -> Result<String, String> {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or("file name is not text")?;
    if !name.is_ascii() || name.len() > FILE_NAME_LIMIT {
        return Err(format!(
            "file name {name:?} must be ASCII of at most {FILE_NAME_LIMIT} characters \
             (an XCONTENT_DATA name): rename the file"
        ));
    }
    Ok(name.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_or_foreign_names_are_refused() {
        assert_eq!(file_name(Path::new("/x/ABCDEF0123")).unwrap(), "ABCDEF0123");
        assert!(file_name(Path::new(&format!("/x/{}", "A".repeat(42)))).is_ok());
        assert!(file_name(Path::new(&format!("/x/{}", "a".repeat(43)))).is_err());
        assert!(file_name(Path::new("/x/дополнение")).is_err());
    }

    /// Real packages (env FREY_TEST_DLC=<directory>,<title id hex>): every file is taken, its
    /// root directory reads, and the log names each one
    #[test]
    #[ignore = "needs DLC packages on the host"]
    fn real_packages_open() {
        let setting = std::env::var("FREY_TEST_DLC").expect("FREY_TEST_DLC=<directory>,<title>");
        let (directory, title) = setting.split_once(',').unwrap();
        let title = u32::from_str_radix(title, 16).unwrap();
        let (found, log) = open_for_title(&[PathBuf::from(directory)], title);
        for line in &log {
            eprintln!("{line}");
        }
        assert!(!found.is_empty());
        assert_eq!(found.len(), log.len(), "every package taken");
        for dlc in &found {
            let root = dlc.volume.read_dir("").unwrap();
            eprintln!("{}: {} entries in the root", dlc.file_name, root.len());
            assert!(!root.is_empty());
        }
    }

    #[test]
    fn other_files_are_left_out_with_a_reason() {
        let directory = std::env::temp_dir().join(format!("frey-dlc-test-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("readme.txt"), b"not a package").unwrap();
        let (found, log) = open_for_title(&[directory.clone()], 0x4D53_0001);
        assert!(found.is_empty());
        assert_eq!(log.len(), 1);
        assert!(log[0].contains("not a CON/LIVE/PIRS package"), "{}", log[0]);
        std::fs::remove_dir_all(&directory).unwrap();
    }
}
