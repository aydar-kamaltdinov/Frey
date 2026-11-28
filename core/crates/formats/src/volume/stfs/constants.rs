// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! STFS (Secure Transacted File System) layout: XBLA games, title updates, DLC.
//! Source: Free60 "STFS"; block numbering checked on the Beyond Good & Evil HD package.

pub const BLOCK_SIZE: u64 = 0x1000;
/// Data blocks covered by one level-0 hash table; level-1 covers this many squared
pub const BLOCKS_PER_HASH_TABLE: u64 = 0xAA;
pub const BLOCKS_PER_LEVEL1_TABLE: u64 = 0x70E4;
/// Distance between consecutive level-0 hash tables, in blocks, by package type
pub const LEVEL0_STEP_SINGLE_COPY: u64 = 0xAB;
pub const LEVEL0_STEP_TWO_COPIES: u64 = 0xAC;

/// Descriptor `block_separation` bit 0 set: one copy of every hash table ("female" package);
/// clear: two alternating copies. The shift below doubles table offsets for two copies.
pub const SEPARATION_SINGLE_TABLE_COPY: u8 = 0x01;

/// Hash table entry: SHA-1 of the block, status byte, next block of the file (u24 BE)
pub const HASH_ENTRY_SIZE: u64 = 0x18;
pub const HASH_ENTRY_NEXT_BLOCK: usize = 0x15;

/// File table entry (0x40 bytes, mixed byte order)
pub const FILE_ENTRY_SIZE: usize = 0x40;
pub const FILE_ENTRY_NAME: usize = 0x00;
pub const FILE_ENTRY_NAME_MAX: usize = 0x28;
pub const FILE_ENTRY_FLAGS: usize = 0x28;
pub const FILE_ENTRY_BLOCKS: usize = 0x29; // u24 LE
pub const FILE_ENTRY_FIRST_BLOCK: usize = 0x2F; // u24 LE
pub const FILE_ENTRY_PARENT: usize = 0x32; // u16 BE, ROOT_PARENT for the root
pub const FILE_ENTRY_SIZE_BYTES: usize = 0x34; // u32 BE
pub const FLAGS_NAME_LENGTH_MASK: u8 = 0x3F;
pub const FLAG_CONSECUTIVE_BLOCKS: u8 = 0x40;
pub const FLAG_DIRECTORY: u8 = 0x80;
pub const ROOT_PARENT: u16 = 0xFFFF;

/// Bounds against corrupted packages
pub const MAX_FILE_TABLE_BLOCKS: u32 = 0x1000;
/// Block numbers are 24-bit
pub const MAX_BLOCK: u32 = 0xFF_FFFF;
