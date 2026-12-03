// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XEX2 headers: the fixed file header, the optional header directory and the typed views over
//! the optional headers the library and the loader need.

use super::constants::*;
use crate::bytes::Bytes;
use crate::error::{Error, Result};

#[derive(Clone, Debug)]
pub struct OptionalHeader {
    pub key: u32,
    /// Inline value or offset, depending on the key's low byte
    pub value: u32,
}

/// Title identity from the execution info header.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecutionInfo {
    pub media_id: u32,
    pub version: u32,
    pub base_version: u32,
    pub title_id: u32,
    pub platform: u8,
    pub executable_type: u8,
    pub disc_number: u8,
    pub disc_count: u8,
    pub savegame_id: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Compression {
    None,
    /// (data bytes, zero bytes) runs
    Basic(Vec<(u32, u32)>),
    /// LZX: window size and the size of the first compressed block
    Normal {
        window_size: u32,
        first_block_size: u32,
    },
    /// LZX delta patch (`default.xexp`): window size, first block size and first block SHA-1
    Delta {
        window_size: u32,
        first_block_size: u32,
        first_block_sha1: [u8; SHA1_SIZE],
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileFormat {
    pub encrypted: bool,
    pub compression: Compression,
}

/// The fields of the security info used to decode and place the image.
#[derive(Clone, Copy, Debug)]
pub struct SecurityInfo {
    pub image_size: u32,
    pub image_flags: u32,
    pub load_address: u32,
    pub encrypted_file_key: [u8; AES_KEY_SIZE],
    pub region: u32,
    pub allowed_media: u32,
}

#[derive(Clone, Debug)]
pub struct XexHeader {
    pub module_flags: u32,
    pub pe_data_offset: u32,
    pub security_offset: u32,
    pub optional: Vec<OptionalHeader>,
}

impl XexHeader {
    pub fn parse(raw: &[u8]) -> Result<Self> {
        let bytes = Bytes::new(raw);
        if bytes.slice(0, 4)? != MAGIC {
            return Err(Error::malformed("not an XEX2 executable"));
        }
        let count = bytes.u32_be(OPTIONAL_HEADER_COUNT)?;
        if count > MAX_OPTIONAL_HEADERS {
            return Err(Error::malformed(format!("{count} optional headers")));
        }
        let optional = (0..count as usize)
            .map(|index| {
                let at = OPTIONAL_HEADERS + index * OPTIONAL_HEADER_ENTRY_SIZE;
                Ok(OptionalHeader {
                    key: bytes.u32_be(at)?,
                    value: bytes.u32_be(at + 4)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            module_flags: bytes.u32_be(MODULE_FLAGS)?,
            pe_data_offset: bytes.u32_be(PE_DATA_OFFSET)?,
            security_offset: bytes.u32_be(SECURITY_INFO_OFFSET)?,
            optional,
        })
    }

    fn find(&self, key: u32) -> Option<&OptionalHeader> {
        self.optional.iter().find(|header| header.key == key)
    }

    /// The inline value of a small optional header (entry point, image base, stack size).
    pub fn value(&self, key: u32) -> Option<u32> {
        self.find(key)
            .filter(|header| header.key & KEY_SIZE_MASK <= KEY_SIZE_INLINE_MAX)
            .map(|header| header.value)
    }

    /// The data of an optional header stored out of line, bounded by `raw`.
    pub fn data<'a>(&self, raw: &'a [u8], key: u32) -> Result<Option<&'a [u8]>> {
        let Some(header) = self.find(key) else {
            return Ok(None);
        };
        let size_code = header.key & KEY_SIZE_MASK;
        if size_code <= KEY_SIZE_INLINE_MAX {
            return Err(Error::malformed(format!(
                "optional header {key:#x} is inline"
            )));
        }
        let bytes = Bytes::new(raw);
        let offset = header.value as usize;
        let size = if size_code == KEY_SIZE_PREFIXED {
            bytes.u32_be(offset)? as usize
        } else {
            size_code as usize * KEY_SIZE_UNIT
        };
        bytes.slice(offset, size).map(Some)
    }

    pub fn execution_info(&self, raw: &[u8]) -> Result<Option<ExecutionInfo>> {
        let Some(data) = self.data(raw, KEY_EXECUTION_INFO)? else {
            return Ok(None);
        };
        let info = Bytes::new(data).sub(0, EXECUTION_INFO_SIZE)?;
        Ok(Some(ExecutionInfo {
            media_id: info.u32_be(EXECUTION_MEDIA_ID)?,
            version: info.u32_be(EXECUTION_VERSION)?,
            base_version: info.u32_be(EXECUTION_BASE_VERSION)?,
            title_id: info.u32_be(EXECUTION_TITLE_ID)?,
            platform: info.u8(EXECUTION_PLATFORM)?,
            executable_type: info.u8(EXECUTION_EXECUTABLE_TYPE)?,
            disc_number: info.u8(EXECUTION_DISC_NUMBER)?,
            disc_count: info.u8(EXECUTION_DISC_COUNT)?,
            savegame_id: info.u32_be(EXECUTION_SAVEGAME_ID)?,
        }))
    }

    pub fn file_format(&self, raw: &[u8]) -> Result<FileFormat> {
        let data = self
            .data(raw, KEY_FILE_FORMAT_INFO)?
            .ok_or_else(|| Error::malformed("XEX without file format info"))?;
        let info = Bytes::new(data);
        let encrypted = match info.u16_be(FORMAT_ENCRYPTION)? {
            ENCRYPTION_NONE => false,
            ENCRYPTION_NORMAL => true,
            other => return Err(Error::unsupported(format!("XEX encryption type {other}"))),
        };
        let compression = match info.u16_be(FORMAT_COMPRESSION)? {
            COMPRESSION_NONE => Compression::None,
            COMPRESSION_BASIC => {
                let body = info.slice(FORMAT_BODY, data.len() - FORMAT_BODY)?;
                let blocks = body
                    .chunks_exact(BASIC_BLOCK_SIZE)
                    .map(|pair| {
                        let pair = Bytes::new(pair);
                        Ok((pair.u32_be(0)?, pair.u32_be(4)?))
                    })
                    .collect::<Result<_>>()?;
                Compression::Basic(blocks)
            }
            COMPRESSION_NORMAL => Compression::Normal {
                window_size: info.u32_be(NORMAL_WINDOW_SIZE)?,
                first_block_size: info.u32_be(NORMAL_FIRST_BLOCK_SIZE)?,
            },
            COMPRESSION_DELTA => {
                let mut first_block_sha1 = [0u8; SHA1_SIZE];
                first_block_sha1.copy_from_slice(info.slice(NORMAL_FIRST_BLOCK_HASH, SHA1_SIZE)?);
                Compression::Delta {
                    window_size: info.u32_be(NORMAL_WINDOW_SIZE)?,
                    first_block_size: info.u32_be(NORMAL_FIRST_BLOCK_SIZE)?,
                    first_block_sha1,
                }
            }
            other => return Err(Error::unsupported(format!("XEX compression type {other}"))),
        };
        Ok(FileFormat {
            encrypted,
            compression,
        })
    }

    pub fn security_info(&self, raw: &[u8]) -> Result<SecurityInfo> {
        let bytes = Bytes::new(raw);
        let base = self.security_offset as usize;
        let mut key = [0u8; AES_KEY_SIZE];
        key.copy_from_slice(bytes.slice(base + SECURITY_FILE_KEY, AES_KEY_SIZE)?);
        Ok(SecurityInfo {
            image_size: bytes.u32_be(base + SECURITY_IMAGE_SIZE)?,
            image_flags: bytes.u32_be(base + SECURITY_IMAGE_FLAGS)?,
            load_address: bytes.u32_be(base + SECURITY_LOAD_ADDRESS)?,
            encrypted_file_key: key,
            region: bytes.u32_be(base + SECURITY_REGION)?,
            allowed_media: bytes.u32_be(base + SECURITY_ALLOWED_MEDIA)?,
        })
    }

    /// Original PE file name (`default.exe`), when present.
    pub fn original_name(&self, raw: &[u8]) -> Result<Option<String>> {
        let Some(data) = self.data(raw, KEY_ORIGINAL_PE_NAME)? else {
            return Ok(None);
        };
        let bytes = Bytes::new(data);
        Ok(Some(bytes.text(4, data.len().saturating_sub(4))?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A header with an inline entry point and one size-prefixed header.
    fn header() -> Vec<u8> {
        let mut raw = vec![0u8; 0x40];
        raw[..4].copy_from_slice(MAGIC);
        raw[OPTIONAL_HEADER_COUNT..OPTIONAL_HEADER_COUNT + 4].copy_from_slice(&2u32.to_be_bytes());
        let entries: [(u32, u32); 2] =
            [(KEY_ENTRY_POINT, 0x8200_0000), (KEY_ORIGINAL_PE_NAME, 0x28)];
        for (index, (key, value)) in entries.iter().enumerate() {
            let at = OPTIONAL_HEADERS + index * OPTIONAL_HEADER_ENTRY_SIZE;
            raw[at..at + 4].copy_from_slice(&key.to_be_bytes());
            raw[at + 4..at + 8].copy_from_slice(&value.to_be_bytes());
        }
        raw[0x28..0x2C].copy_from_slice(&16u32.to_be_bytes());
        raw[0x2C..0x37].copy_from_slice(b"default.exe");
        raw
    }

    #[test]
    fn reads_inline_and_prefixed_optional_headers() {
        let raw = header();
        let parsed = XexHeader::parse(&raw).unwrap();
        assert_eq!(parsed.value(KEY_ENTRY_POINT), Some(0x8200_0000));
        assert_eq!(
            parsed.original_name(&raw).unwrap().as_deref(),
            Some("default.exe")
        );
        assert_eq!(parsed.value(KEY_IMAGE_BASE_ADDRESS), None);
    }

    #[test]
    fn rejects_out_of_bounds_header_data() {
        let mut raw = header();
        raw[0x28..0x2C].copy_from_slice(&0x1000u32.to_be_bytes());
        let parsed = XexHeader::parse(&raw).unwrap();
        assert!(parsed.original_name(&raw).is_err());
    }
}
