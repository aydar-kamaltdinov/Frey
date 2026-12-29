// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Prefer atomic exchange. On filesystems without it (including some Android
//! storage mounts), keep the old package readable until the new one is in place.
//! Staging and live data must be siblings. This is not a power-loss durability barrier.

use std::io;
use std::path::{Path, PathBuf};

// A literal percent sign in a slot name is always escaped.
pub(super) const BACKUP_SUFFIX: &str = "%old";

fn backup_path(live: &Path) -> PathBuf {
    let mut path = live.as_os_str().to_owned();
    path.push(BACKUP_SUFFIX);
    path.into()
}

pub(super) fn remove_backup(live: &Path) -> io::Result<()> {
    match std::fs::remove_dir_all(backup_path(live)) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

pub(super) fn publish(staged: &Path, live: &Path) -> io::Result<()> {
    if !live.try_exists()? {
        std::fs::rename(staged, live)?;
        let _ = remove_backup(live);
        return Ok(());
    }
    if let Err(error) = exchange(staged, live) {
        use io::ErrorKind::*;
        return match error.kind() {
            Unsupported | InvalidInput | PermissionDenied => replace_with_backup(staged, live),
            _ => Err(error),
        };
    }
    // The commit already succeeded. A later save can retry cleanup.
    let _ = std::fs::remove_dir_all(staged);
    Ok(())
}

fn replace_with_backup(staged: &Path, live: &Path) -> io::Result<()> {
    let backup = backup_path(live);
    remove_backup(live)?;
    std::fs::rename(live, &backup)?;
    if let Err(error) = std::fs::rename(staged, live) {
        // If rollback fails, enumeration still finds the previous package.
        let _ = std::fs::rename(backup, live);
        return Err(error);
    }
    let _ = remove_backup(live);
    Ok(())
}

#[cfg(any(target_os = "android", target_os = "linux", target_os = "macos"))]
fn exchange(staged: &Path, live: &Path) -> io::Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let staged = CString::new(staged.as_os_str().as_bytes())?;
    let live = CString::new(live.as_os_str().as_bytes())?;
    // Android's stdio.h exposes renameat2 only from API 30. Frey supports API 29.
    #[cfg(any(target_os = "android", target_os = "linux"))]
    // SAFETY: both paths are live NUL-terminated strings for the duration of the syscall.
    let result = unsafe {
        libc::syscall(
            libc::SYS_renameat2,
            libc::AT_FDCWD,
            staged.as_ptr(),
            libc::AT_FDCWD,
            live.as_ptr(),
            libc::RENAME_EXCHANGE,
        )
    };
    #[cfg(target_os = "macos")]
    // SAFETY: renamex_np borrows both NUL-terminated paths only for this call.
    let result = unsafe { libc::renamex_np(staged.as_ptr(), live.as_ptr(), libc::RENAME_SWAP) };
    if result == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(not(any(target_os = "android", target_os = "linux", target_os = "macos")))]
fn exchange(_: &Path, _: &Path) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "atomic save exchange unavailable",
    ))
}

#[cfg(test)]
mod tests {
    use super::super::tests::Scratch;
    use super::*;

    #[test]
    fn fallback_rolls_back_and_retries() {
        let scratch = Scratch::new("fallback");
        let live = scratch.0.join("slot");
        let staged = scratch.0.join("slot.partial");
        std::fs::create_dir_all(live.join("old")).unwrap();
        assert!(replace_with_backup(&staged, &live).is_err());
        assert!(live.join("old").exists());
        std::fs::create_dir_all(staged.join("new")).unwrap();
        replace_with_backup(&staged, &live).unwrap();
        assert!(live.join("new").exists());
        assert!(!backup_path(&live).exists());
    }
}
