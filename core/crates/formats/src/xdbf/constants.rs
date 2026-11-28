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

/// String table ('XSTR'): magic, version, size, u16 count, then (u16 id, u16 length, UTF-8)
pub const XSTR_MAGIC: &[u8; 4] = b"XSTR";
pub const XSTR_COUNT: usize = 0x0C;
pub const XSTR_ENTRIES: usize = 0x0E;

/// Language ids (string table entry ids)
pub const LANGUAGE_ENGLISH: u64 = 1;
