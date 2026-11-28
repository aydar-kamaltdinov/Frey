// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Export names of the system libraries, by ordinal (see each table's header for its source).

mod xam;
mod xboxkrnl;

pub use xam::XAM;
pub use xboxkrnl::XBOXKRNL;

/// The name of `ordinal` in `library` (`xboxkrnl.exe`, `xam.xex`), if known.
pub fn lookup(library: &str, ordinal: u16) -> Option<&'static str> {
    let table = match library.to_ascii_lowercase().as_str() {
        "xboxkrnl.exe" => XBOXKRNL,
        "xam.xex" => XAM,
        _ => return None,
    };
    table
        .binary_search_by_key(&ordinal, |(number, _)| *number)
        .ok()
        .map(|index| table[index].1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_names_by_library_and_ordinal() {
        assert_eq!(lookup("xboxkrnl.exe", 1), Some("DbgBreakPoint"));
        assert_eq!(lookup("XAM.XEX", 1), Some("NetDll_WSAStartup"));
        assert_eq!(lookup("unknown.xex", 1), None);
    }

    #[test]
    fn tables_are_sorted_for_binary_search() {
        assert!(XBOXKRNL.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert!(XAM.windows(2).all(|pair| pair[0].0 < pair[1].0));
    }
}
