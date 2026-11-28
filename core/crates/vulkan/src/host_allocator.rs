// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Settings of the host's allocator (Android's Scudo) for the driver's allocations.
//!
//! Adreno's driver takes a block from the C allocator for every rendering pass and frees
//! them all when the command pool is reset. The blocks are larger than Scudo's size classes,
//! so each comes from its secondary allocator: by default it keeps 32 freed blocks and gives
//! their pages back at once, and a frame of Forza Horizon 2 begins 225 passes. Every pass
//! then mapped fresh memory (`mmap`, page faults to zero it; 6 % of the GPU thread) and every
//! pool reset unmapped it. With more freed blocks kept, and kept for a while, they are reused.
//!
//! Source: bionic's `malloc.h` (`M_DECAY_TIME`, `M_CACHE_COUNT_MAX`, `M_CACHE_SIZE_MAX`).

/// `M_DECAY_TIME`: 1 releases unused pages after an interval, not at once (the framework
/// sets this for the foreground app; command-line tools start with 0)
#[cfg(target_os = "android")]
const M_DECAY_TIME: libc::c_int = -100;
/// `M_CACHE_COUNT_MAX`: freed blocks the secondary allocator keeps for reuse
#[cfg(target_os = "android")]
const M_CACHE_COUNT_MAX: libc::c_int = -200;
/// Blocks kept: Scudo's table on Android holds this many at most
#[cfg(target_os = "android")]
const KEPT_BLOCKS: libc::c_int = 256;
/// `M_CACHE_SIZE_MAX`: the largest freed block kept. The default left the driver's per-pass
/// blocks out: with only the count raised (0.0.90) every pass still mapped fresh memory,
/// 8 % of the GPU thread in the kernel (`mmap`, page faults, in the app's profile)
#[cfg(target_os = "android")]
const M_CACHE_SIZE_MAX: libc::c_int = -201;
/// Bytes of the largest block kept
#[cfg(target_os = "android")]
const KEPT_BLOCK_BYTES: libc::c_int = 16 << 20;

#[cfg(target_os = "android")]
extern "C" {
    /// bionic `mallopt(int option, int value)`: 0 when refused
    fn mallopt(option: libc::c_int, value: libc::c_int) -> libc::c_int;
}

/// Applies the settings; what was refused, for the renderer's log (nothing elsewhere)
pub fn tune() -> Vec<String> {
    #[cfg(target_os = "android")]
    {
        let mut refused = Vec::new();
        for (name, option, value) in [
            ("M_DECAY_TIME", M_DECAY_TIME, 1),
            ("M_CACHE_COUNT_MAX", M_CACHE_COUNT_MAX, KEPT_BLOCKS),
            ("M_CACHE_SIZE_MAX", M_CACHE_SIZE_MAX, KEPT_BLOCK_BYTES),
        ] {
            // SAFETY: a libc call with integer arguments; it returns 0 when it refuses
            if unsafe { mallopt(option, value) } == 0 {
                refused.push(format!("host allocator: mallopt({name}, {value}) refused"));
            }
        }
        refused
    }
    #[cfg(not(target_os = "android"))]
    Vec::new()
}
