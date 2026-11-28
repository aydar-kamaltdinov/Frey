// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! SVOD (Games on Demand data files) layout. Source: Free60 "STFS"/"SVOD" notes, checked on the
//! Forza Horizon 2 dump (GDFX descriptor found at 0x12000 of Data0000 = logical 0x10000).

/// Data and hash blocks are 4 KiB
pub const BLOCK_SIZE: u64 = 0x1000;
/// Each data file starts with one master hash block
pub const MASTER_HASH_BLOCKS: u64 = 1;
/// A group is one hash block followed by this many data blocks
pub const DATA_BLOCKS_PER_GROUP: u64 = 0xCC;
pub const HASH_BLOCKS_PER_GROUP: u64 = 1;
/// Groups in one data file (a full file is 0xA290000 bytes)
pub const GROUPS_PER_FILE: u64 = 0xCB;
pub const DATA_BLOCKS_PER_FILE: u64 = DATA_BLOCKS_PER_GROUP * GROUPS_PER_FILE;
pub const GROUP_SIZE: u64 = (HASH_BLOCKS_PER_GROUP + DATA_BLOCKS_PER_GROUP) * BLOCK_SIZE;

/// Data files are named Data0000, Data0001, ... in `<header>.data/`
pub const DATA_DIRECTORY_SUFFIX: &str = ".data";
pub const DATA_FILE_PREFIX: &str = "Data";

/// Descriptor flag: "enhanced GDF layout" — the GDFX image does not start at logical 0.
/// No dump with it has been seen yet, so it is rejected until one can be checked.
pub const FLAG_ENHANCED_GDF_LAYOUT: u8 = 0x40;
