// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The console language checked against the disc at start: games keep a language's text or
//! speech in files named after it (Far Cry 3: `worlds/multicommon/multicommon_english.dat`).
//! A disc that has files for some languages but none for the console's one (a release in one
//! language) stops such a game at its disc error screen; it runs in a language it has instead.

use frey_formats::volume::{walk_files, Volume};

use super::xconfig::LANGUAGE_ENGLISH;

/// Language names in file names, by XC_LANGUAGE id; whole words only, so short codes that
/// also mean other things are left out
const NAMES: [(u32, &str); 12] = [
    (1, "english"),
    (2, "japanese"),
    (3, "german"),
    (4, "french"),
    (5, "spanish"),
    (6, "italian"),
    (7, "korean"),
    (8, "tchinese"),
    (9, "portuguese"),
    (10, "schinese"),
    (11, "polish"),
    (12, "russian"),
];

/// The languages the disc has files for: a language's name as a whole word of a file name
/// (words split at `_`, `-`, `.` and spaces), in id order
pub fn languages(volume: &dyn Volume) -> Vec<u32> {
    let Ok(files) = walk_files(volume) else {
        return Vec::new();
    };
    let mut found: Vec<u32> = Vec::new();
    for (path, _) in &files {
        let name = path.rsplit('/').next().unwrap_or(path).to_ascii_lowercase();
        for word in name.split(['_', '-', '.', ' ']) {
            let id = NAMES
                .iter()
                .find(|(_, language)| *language == word)
                .map(|(id, _)| *id);
            if let Some(id) = id.filter(|id| !found.contains(id)) {
                found.push(id);
            }
        }
    }
    found.sort_unstable();
    found
}

/// The language to run in: `language` when the disc has its files or names no language at
/// all; else the disc's only one, English among several, or the first by id. The reason when
/// it changes
pub fn checked(language: u32, on_disc: &[u32]) -> (u32, Option<String>) {
    if on_disc.is_empty() || on_disc.contains(&language) {
        return (language, None);
    }
    let chosen = if on_disc.contains(&LANGUAGE_ENGLISH) {
        LANGUAGE_ENGLISH
    } else {
        on_disc[0]
    };
    (
        chosen,
        Some(format!(
            "console language {language}: the disc has no files for it, only for {on_disc:?}; runs in {chosen}"
        )),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_language_moves_to_one_the_disc_has() {
        assert_eq!(checked(1, &[12]).0, 12);
        assert_eq!(checked(12, &[1, 3, 4]).0, 1);
        assert_eq!(checked(12, &[3, 4]).0, 3);
        assert_eq!(checked(4, &[1, 4]), (4, None));
        assert_eq!(checked(4, &[]), (4, None));
    }
}
