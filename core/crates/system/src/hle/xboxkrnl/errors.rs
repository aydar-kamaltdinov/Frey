// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! RtlNtStatusToDosError: NTSTATUS → Win32 error code, by the WDK's table of every status
//! with a translation (`nt_status_table`).

use super::super::{Call, Failure, Outcome};
use super::nt_status_table::NT_TO_WIN32;

/// ERROR_MR_MID_NOT_FOUND: what RtlNtStatusToDosError returns for a status without a
/// translation (Windows documentation, RtlNtStatusToDosError)
const MR_MID_NOT_FOUND: u32 = 317;

/// The Win32 error code of NTSTATUS `code`, or None when the table gives it no translation
fn translation(code: u32) -> Option<u32> {
    NT_TO_WIN32
        .binary_search_by_key(&code, |&(status, _)| status)
        .ok()
        .map(|index| NT_TO_WIN32[index].1)
}

/// Codes without a translation are noted: Forza Horizon 2's movie player took the fallback
/// 317 for a failed read (STATUS_PENDING, before it had a mapping here) and closed the movie
pub fn rtl_nt_status_to_dos_error(call: &mut Call) -> Result<Outcome, Failure> {
    let code = call.argument_u32(0);
    let error = translation(code).unwrap_or_else(|| {
        call.kernel.note_once(&format!(
            "RtlNtStatusToDosError: {code:08X} has no translation, {MR_MID_NOT_FOUND}"
        ));
        MR_MID_NOT_FOUND
    });
    Ok(Outcome::Return(error as u64))
}

#[cfg(test)]
mod tests {
    use super::super::super::status;
    use super::*;

    #[test]
    fn the_table_is_sorted_with_one_translation_a_status() {
        assert!(NT_TO_WIN32.windows(2).all(|pair| pair[0].0 < pair[1].0));
    }

    #[test]
    fn statuses_translate_as_the_wdk_table_gives_them() {
        // Rows of the table (ERROR_* values from winerror.h)
        for (code, error) in [
            (status::SUCCESS, 0),
            (status::NO_SUCH_FILE, 2),
            (status::OBJECT_PATH_NOT_FOUND, 3),
            (status::FILE_IS_A_DIRECTORY, 5),
            (status::CONFLICTING_ADDRESSES, 487),
            (status::MEMORY_NOT_ALLOCATED, 487),
            (status::OBJECT_TYPE_MISMATCH, 6),
            (status::SEMAPHORE_LIMIT_EXCEEDED, 298),
            (status::MUTANT_NOT_OWNED, 288),
            (status::OBJECT_NAME_COLLISION, 183),
            (status::DEVICE_NOT_CONNECTED, 1167),
            (status::ORDINAL_NOT_FOUND, 182),
            (status::NOT_FOUND, 1168),
            (status::INVALID_DEVICE_REQUEST, 1),
            (status::TIMEOUT, 1460),
            (status::PENDING, 997),
        ] {
            assert_eq!(translation(code), Some(error), "{code:08X}");
        }
        // STATUS_ALL_SIDS_FILTERED: listed with no Win32 translation
        assert_eq!(translation(0xC000_035E), None);
    }
}
