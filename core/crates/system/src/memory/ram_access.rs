// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! CPU and GPU access the same guest RAM. Use one atomic operation for
//! aligned scalar accesses of matching width. A bulk copy or an unaligned
//! access still needs external synchronization with overlapping writers.

use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering};

/// Loads the bytes of one aligned scalar without borrowing concurrently
/// writable RAM as a Rust slice. A polling load can observe a release from
/// a CPU store or a GPU fence. Bulk transfers are not atomic snapshots.
///
/// # Safety
/// `source` must be readable for `out.len()` bytes and must not overlap
/// `out`. Concurrent writes must be atomic and of the same size.
#[inline(always)]
pub(super) unsafe fn load(source: *mut u8, out: &mut [u8]) {
    macro_rules! once {
        ($atomic:ty, $value:ty) => {
            if source.cast::<$value>().is_aligned() {
                let value = <$atomic>::from_ptr(source.cast()).load(Ordering::Acquire);
                out.copy_from_slice(&value.to_ne_bytes());
                return;
            }
        };
    }
    match out.len() {
        1 => once!(AtomicU8, u8),
        2 => once!(AtomicU16, u16),
        4 => once!(AtomicU32, u32),
        8 => once!(AtomicU64, u64),
        _ => {}
    }
    std::ptr::copy_nonoverlapping(source, out.as_mut_ptr(), out.len());
}

/// Copies `data` to `target`. An aligned value of a guest register's size is one store, as the
/// console's `stb` to `std` are. `memcpy` promises no such thing: bionic's writes four bytes with
/// two stores of the same word, and the second one, freeing a spin lock again, took it from the
/// thread that had got it in between (Halo: Reach's sound workers stopped for ever).
///
/// # Safety
/// `target` must be valid for writes of `data.len()` bytes; other threads may access them only
/// atomically or as guest code does.
#[inline(always)]
pub(super) unsafe fn store(target: *mut u8, data: &[u8]) {
    macro_rules! once {
        ($atomic:ty, $value:ty) => {
            if target.cast::<$value>().is_aligned() {
                if let Ok(bytes) = data.try_into() {
                    let value = <$value>::from_ne_bytes(bytes);
                    return <$atomic>::from_ptr(target.cast()).store(value, Ordering::Relaxed);
                }
            }
        };
    }
    match data.len() {
        1 => once!(AtomicU8, u8),
        2 => once!(AtomicU16, u16),
        4 => once!(AtomicU32, u32),
        8 => once!(AtomicU64, u64),
        _ => {}
    }
    std::ptr::copy_nonoverlapping(data.as_ptr(), target, data.len());
}

#[cfg(test)]
mod tests {
    use super::{load, store};

    #[test]
    fn every_size_and_alignment_accesses_only_the_requested_bytes() {
        let data: Vec<u8> = (1..=16).collect();
        for length in 0..=data.len() {
            for offset in 0..8 {
                let mut words = [0u64; 4];
                let base = words.as_mut_ptr().cast::<u8>();
                // SAFETY: at most 8 + 16 of the 32 bytes
                unsafe { store(base.add(offset), &data[..length]) };
                let mut read = [0; 18];
                // SAFETY: the same in-bounds range, no other access during this load.
                unsafe { load(base.add(offset), &mut read[1..1 + length]) };
                assert_eq!(&read[1..1 + length], &data[..length]);
                assert_eq!((read[0], read[1 + length]), (0, 0));
                let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
                let mut expected = vec![0; bytes.len()];
                expected[offset..offset + length].copy_from_slice(&data[..length]);
                assert_eq!(bytes, expected, "{length} bytes at {offset}");
            }
        }
    }
}
