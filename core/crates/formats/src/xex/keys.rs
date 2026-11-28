// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XEX2 key-encryption keys.
//!
//! The per-file AES key in the security info is itself encrypted with one of two well-known
//! keys: the retail key (published by Free60) or the all-zero key of development kits. A file
//! does not say which one it uses, so the decoder tries both and keeps the one that yields a PE
//! image.

pub const RETAIL: [u8; 16] = [
    0x20, 0xB1, 0x85, 0xA5, 0x9D, 0x28, 0xFD, 0xC3, 0x40, 0x58, 0x3F, 0xBB, 0x08, 0x96, 0xBF, 0x91,
];
pub const DEVKIT: [u8; 16] = [0; 16];

/// Tried in this order
pub const CANDIDATES: [(&str, [u8; 16]); 2] = [("retail", RETAIL), ("devkit", DEVKIT)];
