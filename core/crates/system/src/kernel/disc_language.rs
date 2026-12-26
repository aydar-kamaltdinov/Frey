// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The console language checked against the disc at start: games keep a language's text or
//! speech in files named after it (Far Cry 3: `worlds/multicommon/multicommon_english.dat`).
//! A disc that has files for some languages but none for the console's one (a release in one
//! language) stops such a game at its disc error screen; it runs in a language it has instead.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::Range;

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
/// (words split at `_`, `-`, `.` and spaces), in id order. A file translated to several
/// languages but not named for English, beside the same name without a language, is English
/// there (Halo: CE Anniversary: `sounds_dialogs.fsb`, `sounds_dialogs_german.fsb`, ...)
pub fn languages(volume: &dyn Volume) -> Vec<u32> {
    let Ok(files) = walk_files(volume) else {
        return Vec::new();
    };
    languages_named(files.iter().map(|(path, _)| path.as_str()))
}

fn languages_named<'a>(paths: impl Iterator<Item = &'a str>) -> Vec<u32> {
    let mut found = BTreeSet::new();
    let mut names = HashSet::new();
    let mut translations: HashMap<String, BTreeSet<u32>> = HashMap::new();
    for path in paths {
        let path = path.to_ascii_lowercase();
        let name_start = path.rfind('/').map_or(0, |slash| slash + 1);
        for (id, word) in language_words(&path[name_start..]) {
            found.insert(id);
            // The word and the separator before it left out
            let (start, end) = (name_start + word.start, name_start + word.end);
            if start > name_start {
                let unnamed = format!("{}{}", &path[..start - 1], &path[end..]);
                translations.entry(unnamed).or_default().insert(id);
            }
        }
        names.insert(path);
    }
    let english_unnamed = translations
        .iter()
        .any(|(unnamed, ids)| ids.len() > 1 && names.contains(unnamed));
    if english_unnamed {
        found.insert(LANGUAGE_ENGLISH);
    }
    found.into_iter().collect()
}

/// The languages a file name (lower case) has as whole words, with the words' places in it
fn language_words(name: &str) -> impl Iterator<Item = (u32, Range<usize>)> + '_ {
    let mut start = 0;
    name.split(['_', '-', '.', ' ']).filter_map(move |word| {
        let place = start..start + word.len();
        // Every separator is one byte
        start = place.end + 1;
        NAMES
            .iter()
            .find(|(_, language)| *language == word)
            .map(|(id, _)| (*id, place))
    })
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
    fn the_file_without_a_language_beside_translations_is_english() {
        let halo = [
            "sounds/xbox360/sounds_dialogs.fsb",
            "sounds/xbox360/sounds_dialogs_german.fsb",
            "sounds/xbox360/sounds_dialogs_french.fsb",
        ];
        assert_eq!(languages_named(halo.into_iter()), [1, 3, 4]);
        assert_eq!(checked(12, &languages_named(halo.into_iter())).0, 1);
        // The same name in another folder says nothing
        let apart = ["a/talk.fsb", "b/talk_german.fsb", "b/talk_french.fsb"];
        assert_eq!(languages_named(apart.into_iter()), [3, 4]);
    }

    /// A release in one language keeps the file common to all beside its own (Far Cry 3)
    #[test]
    fn one_translation_does_not_make_the_common_file_english() {
        let release = [
            "worlds/multicommon/multicommon.dat",
            "worlds/multicommon/multicommon_russian.dat",
        ];
        assert_eq!(languages_named(release.into_iter()), [12]);
        assert_eq!(checked(1, &languages_named(release.into_iter())).0, 12);
    }

    #[test]
    fn a_missing_language_moves_to_one_the_disc_has() {
        assert_eq!(checked(1, &[12]).0, 12);
        assert_eq!(checked(12, &[1, 3, 4]).0, 1);
        assert_eq!(checked(12, &[3, 4]).0, 3);
        assert_eq!(checked(4, &[1, 4]), (4, None));
        assert_eq!(checked(4, &[]), (4, None));
    }
}
