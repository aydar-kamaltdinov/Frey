// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Kernel pool blocks (`hle::xboxkrnl::pool`).

use frey_gpu::fast_hash::FastMap as HashMap;

#[derive(Default)]
pub struct Pool {
    /// Live blocks: address → rounded size
    pub live: HashMap<u32, u32>,
    /// Freed blocks by rounded size
    pub free: HashMap<u32, Vec<u32>>,
}
