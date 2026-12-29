// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Walking a games directory (`ROMs/xbox360`) and collecting every dump in it.
//!
//! A damaged or unreadable dump becomes a warning, never the end of the scan. A folder that
//! holds `default.xex` is one game: its subdirectories are game content, not more games.

use std::path::{Path, PathBuf};

use super::{open, GameDump};
use crate::volume::svod::constants::DATA_DIRECTORY_SUFFIX;

/// Bounds against pathological directory trees
pub const MAX_DEPTH: usize = 12;
pub const MAX_ENTRIES: usize = 20_000;

#[derive(Debug, Default)]
pub struct ScanResult {
    pub games: Vec<GameDump>,
    /// (path, reason) of entries that looked like games but could not be read
    pub warnings: Vec<(PathBuf, String)>,
}

pub fn scan(root: &Path) -> ScanResult {
    let mut result = ScanResult::default();
    let mut seen = 0usize;
    walk(root, 0, &mut seen, &mut result);
    result.games.sort_by(|a, b| a.path.cmp(&b.path));
    result
}

fn skipped(name: &str) -> bool {
    name.starts_with('.') || name.to_ascii_lowercase().ends_with(DATA_DIRECTORY_SUFFIX)
}

fn walk(directory: &Path, depth: usize, seen: &mut usize, result: &mut ScanResult) {
    if depth > MAX_DEPTH {
        result
            .warnings
            .push((directory.to_path_buf(), "directory nesting too deep".into()));
        return;
    }
    if depth > 0 {
        match open(directory) {
            Ok(Some(game)) => {
                result.games.push(game);
                return;
            }
            Ok(None) => {}
            Err(error) => {
                result
                    .warnings
                    .push((directory.to_path_buf(), error.to_string()));
                return;
            }
        }
    }
    let entries = match std::fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) => {
            result
                .warnings
                .push((directory.to_path_buf(), error.to_string()));
            return;
        }
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .collect();
    paths.sort();
    for path in paths {
        *seen += 1;
        if *seen > MAX_ENTRIES {
            result
                .warnings
                .push((path, "too many files; scan stopped".into()));
            return;
        }
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        if skipped(&name) {
            continue;
        }
        if path.is_dir() {
            walk(&path, depth + 1, seen, result);
            continue;
        }
        match open(&path) {
            Ok(Some(game)) => result.games.push(game),
            Ok(None) => {}
            Err(error) => result.warnings.push((path, error.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::DumpFormat;
    use crate::xcontent::tests::god_header;

    #[test]
    fn finds_folders_and_packages_but_not_their_content() {
        let root = std::env::temp_dir().join(format!("frey-scan-{}", std::process::id()));
        let nfs = root.join("NFS Most Wanted");
        std::fs::create_dir_all(nfs.join("NFS")).unwrap();
        std::fs::write(nfs.join("default.xex"), b"XEX2").unwrap();
        std::fs::write(nfs.join("NFS/default.xex"), b"XEX2").unwrap();
        let god = root.join("Gears/4D53082D/00007000");
        std::fs::create_dir_all(god.join("C3F9.data")).unwrap();
        std::fs::write(god.join("C3F9"), god_header(0x4D53_082D, "Gears", 1, 1)).unwrap();
        std::fs::write(root.join("systeminfo.txt"), b"text").unwrap();

        std::fs::write(root.join("Race.ZaR"), b"truncated").unwrap();
        let result = scan(&root);
        let formats: Vec<_> = result.games.iter().map(|game| game.format).collect();
        assert_eq!(
            formats,
            [
                DumpFormat::GamesOnDemand,
                DumpFormat::Folder,
                DumpFormat::ZArchive
            ]
        );
        let archive = &result.games[2];
        assert_eq!(archive.file_name(), "Race");
        assert_eq!(archive.format.label(), "ZAR");
        assert!(archive.open_volume().is_err());
        assert!(result.warnings.is_empty(), "{:?}", result.warnings);
        std::fs::remove_dir_all(root).unwrap();
    }
}
