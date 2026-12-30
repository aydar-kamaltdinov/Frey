// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XEX2 executables: `default.xex` of every game.
//!
//! [`Xex::parse`] reads the headers; [`Xex::decode_image`] produces the PE image (decryption
//! and decompression, see [`image`]); imports and resources are read from that image.
//! [`Xex::apply_patch`] gives the executable a title update's `default.xexp` makes of it
//! ([`patch`]).

pub mod constants;
pub mod exports;
pub mod header;
pub mod image;
pub mod imports;
pub mod keys;
pub mod lzx_delta;
pub mod pages;
pub mod patch;
pub mod resources;

use self::constants::*;
use self::exports::Exports;
use self::header::{ExecutionInfo, FileFormat, SecurityInfo, XexHeader};
use self::imports::ImportLibrary;
use self::resources::Resource;
use crate::error::{Error, Result};
use crate::storage::ReadAt;

/// Upper bound for a whole XEX file kept in memory
pub const MAX_FILE_SIZE: u64 = 512 * 1024 * 1024;

pub struct Xex {
    raw: Vec<u8>,
    pub header: XexHeader,
    /// The image of an executable made by [`Self::apply_patch`]: `raw` holds its headers only
    patched_image: Option<image::DecodedImage>,
}

impl Xex {
    pub fn read(storage: &dyn ReadAt) -> Result<Self> {
        if storage.len() > MAX_FILE_SIZE {
            return Err(Error::malformed("XEX larger than 512 MiB"));
        }
        Self::parse(storage.read_vec(0, storage.len() as usize)?)
    }

    pub fn parse(raw: Vec<u8>) -> Result<Self> {
        let header = XexHeader::parse(&raw)?;
        Ok(Self {
            raw,
            header,
            patched_image: None,
        })
    }

    /// An updated executable: its headers and its image, decoded
    fn patched(headers: Vec<u8>, header: XexHeader, image: image::DecodedImage) -> Self {
        Self {
            raw: headers,
            header,
            patched_image: Some(image),
        }
    }

    /// This executable with a title update's delta patch (`default.xexp`) applied
    pub fn apply_patch(&self, patch: &Xex) -> Result<Self> {
        patch::apply(self, patch)
    }

    pub fn raw(&self) -> &[u8] {
        &self.raw
    }

    pub fn execution_info(&self) -> Result<Option<ExecutionInfo>> {
        self.header.execution_info(&self.raw)
    }

    pub fn file_format(&self) -> Result<FileFormat> {
        self.header.file_format(&self.raw)
    }

    pub fn security_info(&self) -> Result<SecurityInfo> {
        self.header.security_info(&self.raw)
    }

    pub fn entry_point(&self) -> Option<u32> {
        self.header.value(KEY_ENTRY_POINT)
    }

    /// Where the image is mapped: the optional header, else the security info's load address.
    pub fn image_base(&self) -> Result<u32> {
        match self.header.value(KEY_IMAGE_BASE_ADDRESS) {
            Some(base) => Ok(base),
            None => Ok(self.security_info()?.load_address),
        }
    }

    pub fn stack_size(&self) -> Option<u32> {
        self.header.value(KEY_DEFAULT_STACK_SIZE)
    }

    pub fn original_name(&self) -> Result<Option<String>> {
        self.header.original_name(&self.raw)
    }

    pub fn import_libraries(&self) -> Result<Vec<ImportLibrary>> {
        match self.header.data(&self.raw, KEY_IMPORT_LIBRARIES)? {
            Some(data) => imports::parse(data),
            None => Ok(Vec::new()),
        }
    }

    pub fn resources(&self) -> Result<Vec<Resource>> {
        match self.header.data(&self.raw, KEY_RESOURCE_INFO)? {
            Some(data) => resources::parse(data),
            None => Ok(Vec::new()),
        }
    }

    /// The module's ordinal and named exports read from its decoded `image`.
    pub fn exports(&self, image: &[u8]) -> Result<Exports> {
        let table = crate::bytes::Bytes::new(&self.raw)
            .u32_be(self.header.security_offset as usize + SECURITY_EXPORT_TABLE)?;
        let ordinals = match table {
            0 => None,
            table => Some(exports::parse(image, self.image_base()?, table)?),
        };
        match self.header.data(&self.raw, KEY_EXPORTS_BY_NAME)? {
            Some(data) => exports::parse_named(image, self.image_base()?, data, ordinals),
            None => Ok(ordinals.unwrap_or_default()),
        }
    }

    pub fn decode_image(&self) -> Result<image::DecodedImage> {
        match &self.patched_image {
            Some(image) => Ok(image.clone()),
            None => image::decode(&self.raw, &self.header),
        }
    }
}
