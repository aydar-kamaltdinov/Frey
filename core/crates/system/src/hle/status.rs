// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! NTSTATUS values returned by kernel functions (Windows NT ntstatus.h, public).

pub const SUCCESS: u32 = 0x0000_0000;
pub const INVALID_PARAMETER: u32 = 0xC000_000D;
pub const NO_MEMORY: u32 = 0xC000_0017;
pub const CONFLICTING_ADDRESSES: u32 = 0xC000_0018;
pub const MEMORY_NOT_ALLOCATED: u32 = 0xC000_00A0;
pub const NOT_IMPLEMENTED: u32 = 0xC000_0002;
pub const OBJECT_NAME_NOT_FOUND: u32 = 0xC000_0034;
pub const INVALID_HANDLE: u32 = 0xC000_0008;
/// Wait results: WAIT_0 + index of the satisfied object
pub const WAIT_0: u32 = 0x0000_0000;
pub const ABANDONED_WAIT_0: u32 = 0x0000_0080;
pub const TIMEOUT: u32 = 0x0000_0102;
pub const PENDING: u32 = 0x0000_0103;
pub const OBJECT_TYPE_MISMATCH: u32 = 0xC000_0024;
pub const SEMAPHORE_LIMIT_EXCEEDED: u32 = 0xC000_0047;
pub const MUTANT_NOT_OWNED: u32 = 0xC000_0046;
pub const BUFFER_OVERFLOW: u32 = 0x8000_0005;
pub const OBJECT_PATH_NOT_FOUND: u32 = 0xC000_003A;
pub const END_OF_FILE: u32 = 0xC000_0011;
pub const IO_DEVICE_ERROR: u32 = 0xC000_0185;
pub const MEDIA_WRITE_PROTECTED: u32 = 0xC000_00A2;
pub const OBJECT_NAME_COLLISION: u32 = 0xC000_0035;
pub const OBJECT_NAME_EXISTS: u32 = 0x4000_0000;
pub const FILE_IS_A_DIRECTORY: u32 = 0xC000_00BA;
pub const DLL_NOT_FOUND: u32 = 0xC000_0135;
pub const DEVICE_NOT_CONNECTED: u32 = 0xC000_009D;
pub const ORDINAL_NOT_FOUND: u32 = 0xC000_0138;
pub const ENTRYPOINT_NOT_FOUND: u32 = 0xC000_0139;
pub const NOT_FOUND: u32 = 0xC000_0225;
pub const NO_MORE_FILES: u32 = 0x8000_0006;
pub const INFO_LENGTH_MISMATCH: u32 = 0xC000_0004;
pub const INVALID_INFO_CLASS: u32 = 0xC000_0003;
pub const NO_SUCH_FILE: u32 = 0xC000_000F;
pub const NOT_A_DIRECTORY: u32 = 0xC000_0103;
pub const INVALID_DEVICE_REQUEST: u32 = 0xC000_0010;
pub const BUFFER_TOO_SMALL: u32 = 0xC000_0023;
