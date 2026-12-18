// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XDBF (title resource database, "SPA") layout. Source: Free60 "XDBF".

pub const MAGIC: &[u8; 4] = b"XDBF";
pub const ENTRY_TABLE_LENGTH: usize = 0x08;
pub const ENTRY_COUNT: usize = 0x0C;
pub const FREE_TABLE_LENGTH: usize = 0x10;
pub const HEADER_SIZE: usize = 0x18;
/// Entry: u16 namespace, u64 id, u32 offset (from the data area), u32 size
pub const ENTRY_SIZE: usize = 18;
pub const ENTRY_NAMESPACE: usize = 0x0;
pub const ENTRY_ID: usize = 0x2;
pub const ENTRY_OFFSET: usize = 0xA;
pub const ENTRY_LENGTH: usize = 0xE;
pub const FREE_ENTRY_SIZE: usize = 8;
pub const MAX_ENTRIES: u32 = 0x10000;

pub const NAMESPACE_METADATA: u16 = 1;
pub const NAMESPACE_IMAGE: u16 = 2;
pub const NAMESPACE_STRING_TABLE: u16 = 3;

/// The title's own image and name use this id
pub const TITLE_ID_ENTRY: u64 = 0x8000;
/// Metadata entry holding the default language ('XSTC')
pub const XSTC_ID: u64 = 0x5853_5443;
pub const XSTC_MAGIC: &[u8; 4] = b"XSTC";
pub const XSTC_DEFAULT_LANGUAGE: usize = 0x0C;

/// Metadata entry holding the achievements ('XACH'): magic, version, size, u16 count, then
/// records. Layout read from UFC Undisputed 3's database (39 records, gamerscore 1000)
pub const XACH_ID: u64 = 0x5841_4348;
pub const XACH_MAGIC: &[u8; 4] = b"XACH";
pub const XACH_COUNT: usize = 0x0C;
pub const XACH_ENTRIES: usize = 0x0E;
/// Record: u16 id, u16 label / description / unachieved text (string ids), u32 image id,
/// u16 gamerscore, u16 unused, u32 flags, 16 bytes unused
pub const XACH_ENTRY_SIZE: usize = 36;
pub const XACH_LABEL: usize = 0x2;
pub const XACH_DESCRIPTION: usize = 0x4;
pub const XACH_UNACHIEVED: usize = 0x6;
pub const XACH_IMAGE: usize = 0x8;
pub const XACH_GAMERSCORE: usize = 0xC;
pub const XACH_FLAGS: usize = 0x10;

/// String table ('XSTR'): magic, version, size, u16 count, then (u16 id, u16 length, UTF-8)
pub const XSTR_MAGIC: &[u8; 4] = b"XSTR";
pub const XSTR_COUNT: usize = 0x0C;
pub const XSTR_ENTRIES: usize = 0x0E;

/// Language ids (string table entry ids)
pub const LANGUAGE_ENGLISH: u64 = 1;
