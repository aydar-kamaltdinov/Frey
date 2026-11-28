// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! GDFX (XGD disc file system) layout. Source: Free60 "GDFX", checked on the Fable II dump.

/// Every GDFX structure is addressed in 2 KiB sectors.
pub const SECTOR_SIZE: u64 = 0x800;
/// The volume descriptor sits in sector 32 of the game partition.
pub const DESCRIPTOR_SECTOR: u64 = 32;
pub const MAGIC: &[u8; 20] = b"MICROSOFT*XBOX*MEDIA";
/// Descriptor fields (little-endian)
pub const DESCRIPTOR_ROOT_SECTOR: usize = 0x14;
pub const DESCRIPTOR_ROOT_SIZE: usize = 0x18;

/// Where the game partition starts inside a disc image, tried in this order:
/// an extracted partition (XISO), XGD2 (Fable II: 0xFD90000), XGD3, XGD1.
pub const PARTITION_OFFSETS: [u64; 4] = [0, 0xFD9_0000, 0x208_0000, 0x1830_0000];

/// Directory entry (little-endian): left/right subtree offsets in dwords, first sector, size,
/// attributes, name length, then the name; entries are 4-byte aligned.
pub const ENTRY_LEFT: usize = 0x0;
pub const ENTRY_RIGHT: usize = 0x2;
pub const ENTRY_SECTOR: usize = 0x4;
pub const ENTRY_SIZE: usize = 0x8;
pub const ENTRY_ATTRIBUTES: usize = 0xC;
pub const ENTRY_NAME_LENGTH: usize = 0xD;
pub const ENTRY_NAME: usize = 0xE;
pub const ENTRY_ALIGNMENT: usize = 4;
/// Subtree offsets count 4-byte units from the start of the directory
pub const SUBTREE_UNIT: usize = 4;
/// A left offset of 0xFFFF marks sector padding, not an entry
pub const PADDING: u16 = 0xFFFF;
pub const ATTRIBUTE_DIRECTORY: u8 = 0x10;

/// Bounds against corrupted images
pub const MAX_DIRECTORY_BYTES: u32 = 16 * 1024 * 1024;
pub const MAX_DIRECTORY_ENTRIES: usize = 65536;
