// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Paths inside a volume.
//!
//! Guest code names files like `game:\NFS\ZDIR.BIN` or `\Movies\intro.wmv`; dumps on Android
//! may have changed the letter case. A volume path is therefore a list of components compared
//! without case, separated by either slash. Device prefixes (`game:`) are the system layer's
//! business and never reach a volume.

/// Splits a path into its components, dropping empty ones and `.`.
pub fn components(path: &str) -> Vec<&str> {
    path.split(['/', '\\'])
        .filter(|part| !part.is_empty() && *part != ".")
        .collect()
}

/// Name comparison used by every Xbox 360 file system: ASCII case-insensitive.
pub fn same_name(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

/// The parent path and the final component; the root has no final component.
pub fn split_last(path: &str) -> (Vec<&str>, Option<&str>) {
    let mut parts = components(path);
    let last = parts.pop();
    (parts, last)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_both_separators() {
        assert_eq!(components("\\NFS/ZDIR.BIN"), ["NFS", "ZDIR.BIN"]);
        assert!(components("/").is_empty());
    }

    #[test]
    fn names_compare_without_case() {
        assert!(same_name("default.xex", "DEFAULT.XEX"));
        assert!(!same_name("default.xex", "default.xe"));
    }
}
