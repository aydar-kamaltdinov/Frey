// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XContent package header (CON / LIVE / PIRS). Source: Free60 "STFS" header tables, offsets
//! checked on the Forza Horizon 2 / Gears of War 2 (GOD) and Beyond Good & Evil HD (XBLA) dumps.

pub const MAGIC_CON: &[u8; 4] = b"CON ";
pub const MAGIC_LIVE: &[u8; 4] = b"LIVE";
pub const MAGIC_PIRS: &[u8; 4] = b"PIRS";

/// Bytes read to parse the header including both thumbnails (metadata version 1 layout)
pub const HEADER_READ_SIZE: usize = 0x971A;
/// Shorter prefix that already holds every non-image field
pub const HEADER_FIELDS_END: usize = 0x171A;

/// XCONTENT_LICENSE[16] (xkelib xamXContent.h): licensee id u64, license bits u32, flags u32
pub const LICENSE_DESCRIPTORS: usize = 0x22C;
pub const LICENSE_COUNT: usize = 0x10;
pub const LICENSE_SIZE: usize = 0x10;
pub const LICENSE_BITS: usize = 0x8;
pub const LICENSE_FLAGS: usize = 0xC;

pub const HEADER_SIZE: usize = 0x340;
pub const CONTENT_TYPE: usize = 0x344;
pub const METADATA_VERSION: usize = 0x348;
pub const CONTENT_SIZE: usize = 0x34C;
pub const MEDIA_ID: usize = 0x354;
pub const VERSION: usize = 0x358;
pub const BASE_VERSION: usize = 0x35C;
pub const TITLE_ID: usize = 0x360;
pub const DISC_NUMBER: usize = 0x366;
pub const DISCS_IN_SET: usize = 0x367;
pub const VOLUME_DESCRIPTOR: usize = 0x379;
pub const DATA_FILE_COUNT: usize = 0x39D;
pub const DESCRIPTOR_TYPE: usize = 0x3A9;
pub const DISPLAY_NAME: usize = 0x411;
pub const DISPLAY_NAME_SIZE: usize = 0x80;
pub const TITLE_NAME: usize = 0x1691;
pub const TITLE_NAME_SIZE: usize = 0x80;
pub const THUMBNAIL_SIZE: usize = 0x1712;
pub const TITLE_THUMBNAIL_SIZE: usize = 0x1716;
pub const THUMBNAIL: usize = 0x171A;
pub const TITLE_THUMBNAIL: usize = 0x571A;
pub const THUMBNAIL_MAX: usize = 0x4000;

pub const DESCRIPTOR_TYPE_STFS: u32 = 0;
pub const DESCRIPTOR_TYPE_SVOD: u32 = 1;

/// STFS descriptor fields, relative to VOLUME_DESCRIPTOR
pub const STFS_BLOCK_SEPARATION: usize = 0x02;
pub const STFS_FILE_TABLE_BLOCKS: usize = 0x03; // u16 LE
pub const STFS_FILE_TABLE_FIRST_BLOCK: usize = 0x05; // u24 LE
pub const STFS_ALLOCATED_BLOCKS: usize = 0x1C; // u32 BE

/// SVOD descriptor fields, relative to VOLUME_DESCRIPTOR
pub const SVOD_FLAGS: usize = 0x18;
pub const SVOD_DATA_BLOCKS: usize = 0x19; // u24 BE

/// Content types (field 0x344)
pub const CONTENT_SAVED_GAME: u32 = 0x0000_0001;
pub const CONTENT_MARKETPLACE: u32 = 0x0000_0002;
pub const CONTENT_PUBLISHER: u32 = 0x0000_0003;
pub const CONTENT_INSTALLED_GAME: u32 = 0x0000_4000;
pub const CONTENT_GAME_ON_DEMAND: u32 = 0x0000_7000;
pub const CONTENT_GAME_DEMO: u32 = 0x0008_0000;
pub const CONTENT_THEME: u32 = 0x0003_0000;
pub const CONTENT_GAMER_PICTURE: u32 = 0x0002_0000;
pub const CONTENT_TITLE_UPDATE: u32 = 0x000B_0000;
pub const CONTENT_ARCADE_TITLE: u32 = 0x000D_0000;
pub const CONTENT_XBOX_ORIGINAL_GAME: u32 = 0x0000_5000;
