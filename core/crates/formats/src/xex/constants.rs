// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XEX2 layout. Source: Free60 "XEX"; offsets checked on NFS Most Wanted's default.xex.

pub const MAGIC: &[u8; 4] = b"XEX2";

/// File header (big-endian)
pub const MODULE_FLAGS: usize = 0x04;
pub const PE_DATA_OFFSET: usize = 0x08;
pub const SECURITY_INFO_OFFSET: usize = 0x10;
pub const OPTIONAL_HEADER_COUNT: usize = 0x14;
pub const OPTIONAL_HEADERS: usize = 0x18;
pub const OPTIONAL_HEADER_ENTRY_SIZE: usize = 8;
pub const MAX_OPTIONAL_HEADERS: u32 = 1024;

/// Low byte of an optional header key: how its value is stored
pub const KEY_SIZE_MASK: u32 = 0xFF;
/// 0x00 / 0x01: the value field is the data itself
pub const KEY_SIZE_INLINE_MAX: u32 = 0x01;
/// 0xFF: the value is an offset to data whose first u32 is its total size
pub const KEY_SIZE_PREFIXED: u32 = 0xFF;
/// Otherwise the low byte counts dwords at the offset in the value field
pub const KEY_SIZE_UNIT: usize = 4;

/// Optional header keys
pub const KEY_RESOURCE_INFO: u32 = 0x0000_02FF;
pub const KEY_FILE_FORMAT_INFO: u32 = 0x0000_03FF;
pub const KEY_BASE_REFERENCE: u32 = 0x0000_0405;
pub const KEY_DELTA_PATCH_DESCRIPTOR: u32 = 0x0000_05FF;
pub const KEY_BOUNDING_PATH: u32 = 0x0000_80FF;
pub const KEY_ORIGINAL_BASE_ADDRESS: u32 = 0x0001_0001;
pub const KEY_ENTRY_POINT: u32 = 0x0001_0100;
pub const KEY_IMAGE_BASE_ADDRESS: u32 = 0x0001_0201;
pub const KEY_IMPORT_LIBRARIES: u32 = 0x0001_03FF;
pub const KEY_CHECKSUM_TIMESTAMP: u32 = 0x0001_8002;
pub const KEY_ORIGINAL_PE_NAME: u32 = 0x0001_83FF;
pub const KEY_STATIC_LIBRARIES: u32 = 0x0002_00FF;
pub const KEY_TLS_INFO: u32 = 0x0002_0104;
pub const KEY_DEFAULT_STACK_SIZE: u32 = 0x0002_0200;
pub const KEY_DEFAULT_FILESYSTEM_CACHE_SIZE: u32 = 0x0002_0301;
pub const KEY_DEFAULT_HEAP_SIZE: u32 = 0x0002_0401;
pub const KEY_SYSTEM_FLAGS: u32 = 0x0003_0000;
pub const KEY_EXECUTION_INFO: u32 = 0x0004_0006;
pub const KEY_TITLE_WORKSPACE_SIZE: u32 = 0x0004_0201;
pub const KEY_GAME_RATINGS: u32 = 0x0004_0310;
pub const KEY_LAN_KEY: u32 = 0x0004_0404;
pub const KEY_XBOX360_LOGO: u32 = 0x0004_05FF;
pub const KEY_MULTIDISC_MEDIA_IDS: u32 = 0x0004_06FF;
pub const KEY_ALTERNATE_TITLE_IDS: u32 = 0x0004_07FF;
pub const KEY_ADDITIONAL_TITLE_MEMORY: u32 = 0x0004_0801;
pub const KEY_EXPORTS_BY_NAME: u32 = 0x00E1_0402;

/// Execution info (24 bytes)
pub const EXECUTION_MEDIA_ID: usize = 0x00;
pub const EXECUTION_VERSION: usize = 0x04;
pub const EXECUTION_BASE_VERSION: usize = 0x08;
pub const EXECUTION_TITLE_ID: usize = 0x0C;
pub const EXECUTION_PLATFORM: usize = 0x10;
pub const EXECUTION_EXECUTABLE_TYPE: usize = 0x11;
pub const EXECUTION_DISC_NUMBER: usize = 0x12;
pub const EXECUTION_DISC_COUNT: usize = 0x13;
pub const EXECUTION_SAVEGAME_ID: usize = 0x14;
pub const EXECUTION_INFO_SIZE: usize = 0x18;

/// File format info
pub const FORMAT_INFO_SIZE: usize = 0x00;
pub const FORMAT_ENCRYPTION: usize = 0x04;
pub const FORMAT_COMPRESSION: usize = 0x06;
pub const FORMAT_BODY: usize = 0x08;
pub const ENCRYPTION_NONE: u16 = 0;
pub const ENCRYPTION_NORMAL: u16 = 1;
pub const COMPRESSION_NONE: u16 = 0;
pub const COMPRESSION_BASIC: u16 = 1;
pub const COMPRESSION_NORMAL: u16 = 2;
pub const COMPRESSION_DELTA: u16 = 3;
/// Basic compression: pairs of (data bytes, zero bytes)
pub const BASIC_BLOCK_SIZE: usize = 8;
/// Normal (LZX) compression: window size, then the first block's size and SHA-1
pub const NORMAL_WINDOW_SIZE: usize = 0x08;
pub const NORMAL_FIRST_BLOCK_SIZE: usize = 0x0C;
pub const NORMAL_FIRST_BLOCK_HASH: usize = 0x10;
pub const SHA1_SIZE: usize = 20;
/// Each compressed block starts with the next block's size (4 bytes) and SHA-1 (20 bytes)
pub const LZX_BLOCK_HASH_OFFSET: usize = 4;
pub const LZX_BLOCK_HEADER_SIZE: usize = LZX_BLOCK_HASH_OFFSET + SHA1_SIZE;
/// Compressed chunks inside a block: u16 BE length, then data; length 0 ends the block
pub const LZX_CHUNK_LENGTH_SIZE: usize = 2;
/// One LZX frame decompresses to at most 32 KiB
pub const LZX_FRAME_SIZE: usize = 0x8000;

/// Security info
pub const SECURITY_IMAGE_SIZE: usize = 0x004;
pub const SECURITY_IMAGE_FLAGS: usize = 0x10C;
pub const SECURITY_LOAD_ADDRESS: usize = 0x110;
pub const SECURITY_IMAGE_HASH: usize = 0x114;
pub const SECURITY_FILE_KEY: usize = 0x150;
pub const SECURITY_EXPORT_TABLE: usize = 0x160;
pub const SECURITY_REGION: usize = 0x178;
pub const SECURITY_ALLOWED_MEDIA: usize = 0x17C;
/// The page descriptors ([`super::pages`]): their number, then each a u32 (pages in the bits
/// above the 4 of protection info) and the SHA-1 of what the next one covers
pub const SECURITY_PAGE_COUNT: usize = 0x180;
pub const SECURITY_PAGES: usize = 0x184;
pub const PAGE_DESCRIPTOR_INFO_BITS: u32 = 4;
pub const PAGE_DESCRIPTOR_DIGEST: usize = 4;
pub const PAGE_DESCRIPTOR_SIZE: usize = PAGE_DESCRIPTOR_DIGEST + SHA1_SIZE;
pub const AES_KEY_SIZE: usize = 16;
pub const AES_BLOCK_SIZE: usize = 16;

/// Export table (word indices, see `exports`)
pub const EXPORT_MAGIC: [u32; 3] = [0x4800_0000, 0x0048_5645, 0x4800_0000];
pub const EXPORT_IMAGE_BASE: usize = 8;
pub const EXPORT_COUNT: usize = 9;
pub const EXPORT_FIRST_ORDINAL: usize = 10;
pub const EXPORT_OFFSETS: usize = 11;
/// Upper bound for a module's export count
pub const EXPORT_MAX_COUNT: u32 = 0x1_0000;

/// IMAGE_EXPORT_DIRECTORY (Microsoft PE/COFF, Export Directory Table).
/// XEX stores the directory's RVA and size in KEY_EXPORTS_BY_NAME.
pub const EXPORT_DIRECTORY_SIZE: usize = 0x28;
pub const EXPORT_ORDINAL_BASE: usize = 0x10;
pub const EXPORT_FUNCTION_COUNT: usize = 0x14;
pub const EXPORT_NAME_COUNT: usize = 0x18;
pub const EXPORT_FUNCTION_TABLE: usize = 0x1C;
pub const EXPORT_NAME_TABLE: usize = 0x20;
pub const EXPORT_ORDINAL_TABLE: usize = 0x24;

/// Resource info: u32 size, then entries of name[8], address, size
pub const RESOURCE_ENTRY_SIZE: usize = 16;
pub const RESOURCE_NAME_SIZE: usize = 8;

/// Import libraries: u32 size, u32 string table size, u32 library count, string table, libraries
pub const IMPORT_STRING_TABLE_SIZE: usize = 0x04;
pub const IMPORT_LIBRARY_COUNT: usize = 0x08;
pub const IMPORT_STRING_TABLE: usize = 0x0C;
/// Each name of the string table starts at a multiple of this
pub const IMPORT_NAME_ALIGNMENT: usize = 4;
/// Library record: size, SHA-1, id, version, min version, name index, record count, records
pub const LIBRARY_SIZE: usize = 0x00;
pub const LIBRARY_ID: usize = 0x18;
pub const LIBRARY_VERSION: usize = 0x1C;
pub const LIBRARY_MIN_VERSION: usize = 0x20;
pub const LIBRARY_NAME_INDEX: usize = 0x24;
pub const LIBRARY_RECORD_COUNT: usize = 0x26;
pub const LIBRARY_RECORDS: usize = 0x28;
/// An import record in the image: type << 24 | library index << 16 | ordinal
pub const IMPORT_TYPE_SHIFT: u32 = 24;
pub const IMPORT_ORDINAL_MASK: u32 = 0xFFFF;
pub const IMPORT_TYPE_VARIABLE: u32 = 0;
pub const IMPORT_TYPE_THUNK: u32 = 1;

/// Upper bound for decoded images (the console has 512 MiB in total)
pub const MAX_IMAGE_SIZE: u32 = 256 * 1024 * 1024;
/// PE image signature at the start of a decoded image
pub const PE_DOS_MAGIC: &[u8; 2] = b"MZ";

/// Delta patch descriptor (`KEY_DELTA_PATCH_DESCRIPTOR`, [`super::patch`]). Not read: the
/// source's digest (0x0C, 20 bytes) and image key (0x20, 16 bytes)
pub const DELTA_TARGET_VERSION: usize = 0x04;
pub const DELTA_SOURCE_VERSION: usize = 0x08;
pub const DELTA_TARGET_HEADERS_SIZE: usize = 0x30;
pub const DELTA_HEADERS_SOURCE_OFFSET: usize = 0x34;
pub const DELTA_HEADERS_SOURCE_SIZE: usize = 0x38;
pub const DELTA_HEADERS_TARGET_OFFSET: usize = 0x3C;
pub const DELTA_IMAGE_SOURCE_OFFSET: usize = 0x40;
pub const DELTA_IMAGE_SOURCE_SIZE: usize = 0x44;
pub const DELTA_IMAGE_TARGET_OFFSET: usize = 0x48;
/// The records for the headers, to the descriptor's end
pub const DELTA_HEADER_RECORDS: usize = 0x4C;
/// One delta patch record; an LZX DELTA stream follows unless the compressed length is one
/// of the two special values
pub const DELTA_RECORD_OLD_ADDRESS: usize = 0;
pub const DELTA_RECORD_NEW_ADDRESS: usize = 4;
pub const DELTA_RECORD_LENGTH: usize = 8;
pub const DELTA_RECORD_COMPRESSED_LENGTH: usize = 10;
pub const DELTA_RECORD_SIZE: usize = 12;
pub const DELTA_RECORD_ZEROS: usize = 0;
pub const DELTA_RECORD_COPY: usize = 1;
