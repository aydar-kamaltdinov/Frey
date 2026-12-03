// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XContent package header (CON / LIVE / PIRS): what a package is, which title it belongs to,
//! its names and thumbnails, and where its file system is.
//!
//! Library metadata for GOD and XBLA games comes from here (decision F5): reading the header is
//! one small read, unlike opening the executable inside the package.

pub mod constants;

use self::constants::*;
use crate::bytes::Bytes;
use crate::error::{Error, Result};
use crate::storage::ReadAt;
use crate::volume::stfs::StfsDescriptor;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signature {
    /// Console-signed
    Con,
    /// Xbox Live-signed
    Live,
    /// Microsoft-signed, not from Live
    Pirs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContentKind {
    GameOnDemand,
    InstalledGame,
    ArcadeTitle,
    GameDemo,
    TitleUpdate,
    Marketplace,
    XboxOriginalGame,
    Other(u32),
}

impl ContentKind {
    fn from_raw(raw: u32) -> Self {
        match raw {
            CONTENT_GAME_ON_DEMAND => Self::GameOnDemand,
            CONTENT_INSTALLED_GAME => Self::InstalledGame,
            CONTENT_ARCADE_TITLE => Self::ArcadeTitle,
            CONTENT_GAME_DEMO => Self::GameDemo,
            CONTENT_TITLE_UPDATE => Self::TitleUpdate,
            CONTENT_MARKETPLACE => Self::Marketplace,
            CONTENT_XBOX_ORIGINAL_GAME => Self::XboxOriginalGame,
            other => Self::Other(other),
        }
    }

    /// A package the library shows as a game, as opposed to updates, DLC and saves.
    pub fn is_game(self) -> bool {
        matches!(
            self,
            Self::GameOnDemand | Self::InstalledGame | Self::ArcadeTitle | Self::GameDemo
        )
    }
}

/// One XCONTENT_LICENSE of the header: who the package is licensed to and the bits it grants
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct License {
    /// 16-bit type and 48-bit data; 0 marks an unused slot, all ones anyone
    pub licensee: u64,
    pub bits: u32,
    pub flags: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VolumeDescriptor {
    Stfs(StfsDescriptor),
    Svod { flags: u8, data_blocks: u32 },
}

#[derive(Clone, Debug)]
pub struct XContentHeader {
    pub signature: Signature,
    /// The used license slots (licensee not 0), in header order
    pub licenses: Vec<License>,
    pub header_size: u32,
    pub content_type: u32,
    pub kind: ContentKind,
    pub metadata_version: u32,
    pub content_size: u64,
    pub media_id: u32,
    pub version: u32,
    pub base_version: u32,
    pub title_id: u32,
    pub disc_number: u8,
    pub discs_in_set: u8,
    pub descriptor: VolumeDescriptor,
    pub data_file_count: u32,
    /// Display name in the first (English) locale slot
    pub display_name: String,
    pub title_name: String,
    /// Package thumbnail (PNG), empty when absent or not read
    pub thumbnail: Vec<u8>,
    /// Title thumbnail (PNG), empty when absent or not read
    pub title_thumbnail: Vec<u8>,
}

/// Recognises a package by its first four bytes.
pub fn signature(magic: &[u8]) -> Option<Signature> {
    match magic.get(..4)? {
        m if m == MAGIC_CON => Some(Signature::Con),
        m if m == MAGIC_LIVE => Some(Signature::Live),
        m if m == MAGIC_PIRS => Some(Signature::Pirs),
        _ => None,
    }
}

impl XContentHeader {
    /// Reads and parses the header of a package file, thumbnails included.
    pub fn read(storage: &dyn ReadAt) -> Result<Self> {
        let length = (storage.len() as usize).min(HEADER_READ_SIZE);
        if length < HEADER_FIELDS_END {
            return Err(Error::malformed("file too small for an XContent header"));
        }
        Self::parse(&storage.read_vec(0, length)?)
    }

    pub fn parse(raw: &[u8]) -> Result<Self> {
        let bytes = Bytes::new(raw);
        let signature =
            signature(raw).ok_or_else(|| Error::malformed("not an XContent package"))?;
        let content_type = bytes.u32_be(CONTENT_TYPE)?;
        let descriptor = match bytes.u32_be(DESCRIPTOR_TYPE)? {
            DESCRIPTOR_TYPE_STFS => {
                let d = bytes.sub(VOLUME_DESCRIPTOR, DATA_FILE_COUNT - VOLUME_DESCRIPTOR)?;
                VolumeDescriptor::Stfs(StfsDescriptor {
                    block_separation: d.u8(STFS_BLOCK_SEPARATION)?,
                    file_table_blocks: d.u16_le(STFS_FILE_TABLE_BLOCKS)?,
                    file_table_first_block: d.u24_le(STFS_FILE_TABLE_FIRST_BLOCK)?,
                    allocated_blocks: d.u32_be(STFS_ALLOCATED_BLOCKS)?,
                })
            }
            DESCRIPTOR_TYPE_SVOD => {
                let d = bytes.sub(VOLUME_DESCRIPTOR, DATA_FILE_COUNT - VOLUME_DESCRIPTOR)?;
                VolumeDescriptor::Svod {
                    flags: d.u8(SVOD_FLAGS)?,
                    data_blocks: d.u24_be(SVOD_DATA_BLOCKS)?,
                }
            }
            other => {
                return Err(Error::unsupported(format!(
                    "volume descriptor type {other}"
                )));
            }
        };
        let mut licenses = Vec::new();
        for slot in 0..LICENSE_COUNT {
            let at = LICENSE_DESCRIPTORS + slot * LICENSE_SIZE;
            let licensee = bytes.u64_be(at)?;
            if licensee != 0 {
                licenses.push(License {
                    licensee,
                    bits: bytes.u32_be(at + LICENSE_BITS)?,
                    flags: bytes.u32_be(at + LICENSE_FLAGS)?,
                });
            }
        }
        Ok(Self {
            signature,
            licenses,
            header_size: bytes.u32_be(HEADER_SIZE)?,
            content_type,
            kind: ContentKind::from_raw(content_type),
            metadata_version: bytes.u32_be(METADATA_VERSION)?,
            content_size: bytes.u64_be(CONTENT_SIZE)?,
            media_id: bytes.u32_be(MEDIA_ID)?,
            version: bytes.u32_be(VERSION)?,
            base_version: bytes.u32_be(BASE_VERSION)?,
            title_id: bytes.u32_be(TITLE_ID)?,
            disc_number: bytes.u8(DISC_NUMBER)?,
            discs_in_set: bytes.u8(DISCS_IN_SET)?,
            descriptor,
            data_file_count: bytes.u32_be(DATA_FILE_COUNT)?,
            display_name: bytes.utf16_be(DISPLAY_NAME, DISPLAY_NAME_SIZE)?,
            title_name: bytes.utf16_be(TITLE_NAME, TITLE_NAME_SIZE)?,
            thumbnail: image(&bytes, THUMBNAIL_SIZE, THUMBNAIL),
            title_thumbnail: image(&bytes, TITLE_THUMBNAIL_SIZE, TITLE_THUMBNAIL),
        })
    }

    /// The license bits the package grants: those of every used slot together
    pub fn license_mask(&self) -> u32 {
        self.licenses
            .iter()
            .fold(0, |mask, license| mask | license.bits)
    }

    /// The best name to show: the title name, else the display name.
    pub fn name(&self) -> &str {
        if self.title_name.trim().is_empty() {
            &self.display_name
        } else {
            &self.title_name
        }
    }
}

/// A thumbnail whose size field fits its slot; anything else is treated as absent.
fn image(bytes: &Bytes, size_field: usize, offset: usize) -> Vec<u8> {
    let Ok(size) = bytes.u32_be(size_field) else {
        return Vec::new();
    };
    let size = size as usize;
    if size == 0 || size > THUMBNAIL_MAX {
        return Vec::new();
    }
    bytes
        .slice(offset, size)
        .map(<[u8]>::to_vec)
        .unwrap_or_default()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A minimal GOD header with a 3-byte thumbnail.
    pub fn god_header(title_id: u32, name: &str, data_files: u32, data_blocks: u32) -> Vec<u8> {
        let mut raw = vec![0u8; HEADER_READ_SIZE];
        raw[..4].copy_from_slice(MAGIC_LIVE);
        let put = |raw: &mut Vec<u8>, at: usize, bytes: &[u8]| {
            raw[at..at + bytes.len()].copy_from_slice(bytes)
        };
        put(&mut raw, HEADER_SIZE, &0xAD0Eu32.to_be_bytes());
        put(
            &mut raw,
            CONTENT_TYPE,
            &CONTENT_GAME_ON_DEMAND.to_be_bytes(),
        );
        put(&mut raw, METADATA_VERSION, &2u32.to_be_bytes());
        put(&mut raw, TITLE_ID, &title_id.to_be_bytes());
        put(&mut raw, VOLUME_DESCRIPTOR, &[0x24, 5, 5, 0x11]);
        put(
            &mut raw,
            VOLUME_DESCRIPTOR + SVOD_DATA_BLOCKS,
            &data_blocks.to_be_bytes()[1..],
        );
        put(&mut raw, DATA_FILE_COUNT, &data_files.to_be_bytes());
        put(
            &mut raw,
            DESCRIPTOR_TYPE,
            &DESCRIPTOR_TYPE_SVOD.to_be_bytes(),
        );
        let utf16: Vec<u8> = name.encode_utf16().flat_map(u16::to_be_bytes).collect();
        put(&mut raw, TITLE_NAME, &utf16);
        put(&mut raw, THUMBNAIL_SIZE, &3u32.to_be_bytes());
        put(&mut raw, THUMBNAIL, b"PNG");
        raw
    }

    #[test]
    fn parses_a_games_on_demand_header() {
        let header =
            XContentHeader::parse(&god_header(0x4D53_082D, "Gears of War 2", 40, 0x18FFC1))
                .unwrap();
        assert_eq!(header.signature, Signature::Live);
        assert_eq!(header.kind, ContentKind::GameOnDemand);
        assert_eq!(header.title_id, 0x4D53_082D);
        assert_eq!(header.name(), "Gears of War 2");
        assert_eq!(header.data_file_count, 40);
        assert_eq!(
            header.descriptor,
            VolumeDescriptor::Svod {
                flags: 0,
                data_blocks: 0x18FFC1
            }
        );
        assert_eq!(header.thumbnail, b"PNG");
        assert!(header.title_thumbnail.is_empty());
    }

    #[test]
    fn updates_and_dlc_are_not_games() {
        assert!(!ContentKind::from_raw(CONTENT_TITLE_UPDATE).is_game());
        assert!(!ContentKind::from_raw(CONTENT_MARKETPLACE).is_game());
        assert!(ContentKind::from_raw(CONTENT_ARCADE_TITLE).is_game());
    }

    #[test]
    fn license_slots_give_the_mask() {
        let mut raw = god_header(1, "DLC", 1, 1);
        let put = |raw: &mut Vec<u8>, at: usize, bytes: &[u8]| {
            raw[at..at + bytes.len()].copy_from_slice(bytes)
        };
        put(&mut raw, LICENSE_DESCRIPTORS, &u64::MAX.to_be_bytes());
        put(
            &mut raw,
            LICENSE_DESCRIPTORS + LICENSE_BITS,
            &1u32.to_be_bytes(),
        );
        // Slot 1 unused (licensee 0) though its bits are set: not counted
        put(
            &mut raw,
            LICENSE_DESCRIPTORS + LICENSE_SIZE + LICENSE_BITS,
            &0x80u32.to_be_bytes(),
        );
        let slot = LICENSE_DESCRIPTORS + 2 * LICENSE_SIZE;
        put(&mut raw, slot, &0x0009_0000_0000_1234u64.to_be_bytes());
        put(&mut raw, slot + LICENSE_BITS, &4u32.to_be_bytes());
        let header = XContentHeader::parse(&raw).unwrap();
        assert_eq!(header.licenses.len(), 2);
        assert_eq!(header.license_mask(), 5);
    }

    #[test]
    fn rejects_other_files() {
        assert!(XContentHeader::parse(b"XEX2 not a package").is_err());
        let mut truncated = god_header(1, "x", 1, 1);
        truncated.truncate(0x400);
        assert!(XContentHeader::parse(&truncated).is_err());
    }
}
