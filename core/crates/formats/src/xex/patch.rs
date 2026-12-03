// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Applying a title update's delta patch (`default.xexp`) to the title's executable
//! (`default.xex`): [`apply`] gives the updated executable.
//!
//! A `.xexp` file is an XEX2 container of its own:
//! - its delta patch descriptor (optional header `KEY_DELTA_PATCH_DESCRIPTOR`, layout in
//!   `constants`) names the version it makes and the version it needs, says which piece of
//!   the base headers and of the base image is carried over and where, and ends with the
//!   records that turn the carried-over headers into the updated headers;
//! - its file format info says "delta" with an LZX window size and the first block's size and
//!   SHA-1; its payload (from `pe_data_offset`, AES-128-CBC as an executable's) is a chain of
//!   blocks: the next block's size (u32 BE) and SHA-1, then the records for the image.
//!
//! A record is `old address, new address` (u32 BE), `length, compressed length` (u16 BE): the
//! `length` bytes at `new address` become zeros (compressed length 0), a copy of the bytes at
//! `old address` (1), or the LZX DELTA stream of `compressed length` bytes that follows,
//! decoded against the bytes at `old address` ([`super::lzx_delta`]). Addresses count from
//! where the carried-over piece lands, in the buffer being patched: a record sees what the
//! records before it wrote. A record of length 0 ends the list.
//!
//! The payload's key is its own security info's key decrypted with the *updated* executable's
//! file key; the retail and devkit keys are told apart by the first block's SHA-1. Every
//! block is checked against its SHA-1 before its records are applied, and the image they
//! make against the page hashes of the updated headers ([`super::pages`]).

use std::borrow::Cow;
use std::ops::Range;

use sha1::{Digest, Sha1};

use super::constants::*;
use super::header::{Compression, XexHeader};
use super::image::{decrypt_key, decrypt_payload, DecodedImage};
use super::keys;
use super::lzx_delta::Decoder;
use super::pages;
use super::Xex;
use crate::bytes::Bytes;
use crate::error::{Error, Result};

/// The delta patch descriptor of a `.xexp`
pub struct DeltaPatch<'a> {
    /// The version of the executable the patch makes
    pub target_version: u32,
    /// The version of the executable it applies to (0: not said)
    pub source_version: u32,
    target_headers_size: usize,
    headers: CarriedOver,
    image: CarriedOver,
    header_records: &'a [u8],
}

/// The piece of the base a patched buffer starts from: `size` bytes at `source` of the base,
/// placed at `target` of the new buffer
struct CarriedOver {
    source: usize,
    size: usize,
    target: usize,
}

impl<'a> DeltaPatch<'a> {
    pub fn parse(patch: &'a Xex) -> Result<Self> {
        let data = patch
            .header
            .data(patch.raw(), KEY_DELTA_PATCH_DESCRIPTOR)?
            .ok_or_else(|| Error::malformed("XEXP without a delta patch descriptor"))?;
        let bytes = Bytes::new(data);
        let field = |offset| bytes.u32_be(offset).map(|value| value as usize);
        Ok(Self {
            target_version: bytes.u32_be(DELTA_TARGET_VERSION)?,
            source_version: bytes.u32_be(DELTA_SOURCE_VERSION)?,
            target_headers_size: field(DELTA_TARGET_HEADERS_SIZE)?,
            headers: CarriedOver {
                source: field(DELTA_HEADERS_SOURCE_OFFSET)?,
                size: field(DELTA_HEADERS_SOURCE_SIZE)?,
                target: field(DELTA_HEADERS_TARGET_OFFSET)?,
            },
            image: CarriedOver {
                source: field(DELTA_IMAGE_SOURCE_OFFSET)?,
                size: field(DELTA_IMAGE_SOURCE_SIZE)?,
                target: field(DELTA_IMAGE_TARGET_OFFSET)?,
            },
            header_records: bytes.slice(DELTA_HEADER_RECORDS, data.len() - DELTA_HEADER_RECORDS)?,
        })
    }

    /// Whether the patch applies to an executable of `version`
    pub fn applies_to(&self, version: u32) -> bool {
        self.source_version == 0 || self.source_version == version
    }
}

impl CarriedOver {
    /// A zeroed buffer of `target_size` bytes with the piece of `base` in place
    fn start(&self, base: &[u8], target_size: usize, what: &str) -> Result<Vec<u8>> {
        if target_size == 0 || target_size > MAX_IMAGE_SIZE as usize {
            return Err(Error::malformed(format!(
                "updated {what} of {target_size:#x} bytes"
            )));
        }
        let source = range(self.source, self.size, base.len())
            .ok_or_else(|| Error::malformed(format!("XEXP takes {what} past the base's end")))?;
        let room = target_size.checked_sub(self.target).ok_or_else(|| {
            Error::malformed(format!("XEXP places {what} past the updated ones' end"))
        })?;
        let carried = &base[source][..self.size.min(room)];
        let mut target = vec![0; target_size];
        target[self.target..self.target + carried.len()].copy_from_slice(carried);
        Ok(target)
    }
}

/// `address..address + length` when it lies within `limit`
fn range(address: usize, length: usize, limit: usize) -> Option<Range<usize>> {
    let end = address.checked_add(length)?;
    (end <= limit).then_some(address..end)
}

/// Applies `patch` (a `default.xexp`) to `base` (the `default.xex` it was made for): the
/// updated executable, its headers as the file has them and its image decoded.
pub fn apply(base: &Xex, patch: &Xex) -> Result<Xex> {
    let delta = DeltaPatch::parse(patch)?;
    if let Some(info) = base.execution_info()? {
        if !delta.applies_to(info.version) {
            return Err(Error::malformed(format!(
                "XEXP for version {:08X}, the executable is {:08X}",
                delta.source_version, info.version
            )));
        }
    }
    let format = patch.file_format()?;
    let Compression::Delta {
        window_size,
        first_block_size,
        first_block_sha1,
    } = format.compression
    else {
        return Err(Error::malformed("XEXP without delta compression"));
    };
    let mut patcher = Patcher::new(window_size)?;

    let mut headers = delta
        .headers
        .start(base.raw(), delta.target_headers_size, "headers")?;
    patcher.apply(delta.header_records, &mut headers[delta.headers.target..])?;
    let header = XexHeader::parse(&headers)?;
    let security = header.security_info(&headers)?;

    let first_block = BlockLink {
        size: first_block_size as usize,
        sha1: first_block_sha1,
    };
    let (blocks, key) = decrypted_blocks(
        patch,
        format.encrypted,
        &security.encrypted_file_key,
        &first_block,
    )?;
    let base_image = base.decode_image()?.data;
    let mut image = delta
        .image
        .start(&base_image, security.image_size as usize, "image")?;
    apply_blocks(
        &blocks,
        first_block,
        &mut patcher,
        &mut image[delta.image.target..],
    )?;
    pages::verify(&headers, &header, &image)?;
    Ok(Xex::patched(
        headers,
        header,
        DecodedImage { data: image, key },
    ))
}

/// What a block (or the file format info, for the first) says of the block after it
struct BlockLink {
    size: usize,
    sha1: [u8; SHA1_SIZE],
}

/// The block of `link` at `at`, its SHA-1 checked
fn checked_block<'a>(blocks: &'a [u8], at: usize, link: &BlockLink) -> Result<&'a [u8]> {
    let block = range(at, link.size, blocks.len())
        .map(|range| &blocks[range])
        .ok_or_else(|| Error::malformed("XEXP block past the payload"))?;
    if Sha1::digest(block).as_slice() != link.sha1 {
        return Err(Error::malformed("XEXP block does not have its SHA-1"));
    }
    Ok(block)
}

/// The patch's payload in the clear, and which key-encryption key opened it ("none": it was
/// not encrypted). `target_file_key`: the updated executable's file key, still encrypted.
fn decrypted_blocks<'a>(
    patch: &'a Xex,
    encrypted: bool,
    target_file_key: &[u8; AES_KEY_SIZE],
    first_block: &BlockLink,
) -> Result<(Cow<'a, [u8]>, &'static str)> {
    let payload = patch
        .raw()
        .get(patch.header.pe_data_offset as usize..)
        .ok_or_else(|| Error::malformed("XEXP data offset past the end of the file"))?;
    if !encrypted {
        return Ok((Cow::Borrowed(payload), "none"));
    }
    let patch_key = patch.security_info()?.encrypted_file_key;
    for (name, kek) in keys::CANDIDATES {
        let key = decrypt_key(&decrypt_key(&kek, target_file_key), &patch_key);
        let blocks = decrypt_payload(payload, &key);
        if checked_block(&blocks, 0, first_block).is_ok() {
            return Ok((Cow::Owned(blocks), name));
        }
    }
    Err(Error::malformed(
        "no key gives the first XEXP block its SHA-1",
    ))
}

/// Applies the records of every block of the chain to `image`
fn apply_blocks(
    blocks: &[u8],
    first: BlockLink,
    patcher: &mut Patcher,
    image: &mut [u8],
) -> Result<()> {
    let mut at = 0;
    let mut link = first;
    while link.size != 0 {
        let block = Bytes::new(checked_block(blocks, at, &link)?);
        at += link.size;
        link = BlockLink {
            size: block.u32_be(0)? as usize,
            sha1: block
                .slice(LZX_BLOCK_HASH_OFFSET, SHA1_SIZE)?
                .try_into()
                .expect("a slice of SHA1_SIZE bytes"),
        };
        let records = block.slice(LZX_BLOCK_HEADER_SIZE, block.len() - LZX_BLOCK_HEADER_SIZE)?;
        patcher.apply(records, image)?;
    }
    Ok(())
}

struct Record<'a> {
    old_address: usize,
    new_address: usize,
    length: usize,
    change: Change<'a>,
}

enum Change<'a> {
    Zeros,
    Copy,
    Lzx(&'a [u8]),
}

/// Takes the next record off `records`; None at the record of length 0 or at their end
fn next_record<'a>(records: &mut &'a [u8]) -> Result<Option<Record<'a>>> {
    if records.len() < DELTA_RECORD_SIZE {
        return Ok(None);
    }
    let (fields, rest) = records.split_at(DELTA_RECORD_SIZE);
    let fields = Bytes::new(fields);
    let length = fields.u16_be(DELTA_RECORD_LENGTH)? as usize;
    if length == 0 {
        return Ok(None);
    }
    let (change, rest) = match fields.u16_be(DELTA_RECORD_COMPRESSED_LENGTH)? as usize {
        DELTA_RECORD_ZEROS => (Change::Zeros, rest),
        DELTA_RECORD_COPY => (Change::Copy, rest),
        compressed => {
            let (stream, rest) = rest
                .split_at_checked(compressed)
                .ok_or_else(|| Error::malformed("XEXP record's data past its block"))?;
            (Change::Lzx(stream), rest)
        }
    };
    *records = rest;
    Ok(Some(Record {
        old_address: fields.u32_be(DELTA_RECORD_OLD_ADDRESS)? as usize,
        new_address: fields.u32_be(DELTA_RECORD_NEW_ADDRESS)? as usize,
        length,
        change,
    }))
}

/// Applies records; holds what they need between them
struct Patcher {
    decoder: Decoder,
    /// The most of the old bytes an LZX stream can reach back into
    window_size: usize,
    /// An LZX stream's output before it replaces the bytes at the new address (which the old
    /// bytes it is decoded against may overlap)
    decoded: Vec<u8>,
}

impl Patcher {
    fn new(window_size: u32) -> Result<Self> {
        Ok(Self {
            decoder: Decoder::new(window_size)?,
            window_size: window_size as usize,
            decoded: Vec::new(),
        })
    }

    fn apply(&mut self, mut records: &[u8], target: &mut [u8]) -> Result<()> {
        while let Some(record) = next_record(&mut records)? {
            self.apply_record(&record, target)?;
        }
        Ok(())
    }

    fn apply_record(&mut self, record: &Record, target: &mut [u8]) -> Result<()> {
        let past_end = |what: &str, address: usize| {
            Error::malformed(format!(
                "XEXP record {what} {address:#x}+{:#x} past {:#x}",
                record.length,
                target.len()
            ))
        };
        let new = range(record.new_address, record.length, target.len())
            .ok_or_else(|| past_end("writes", record.new_address))?;
        match record.change {
            Change::Zeros => target[new].fill(0),
            Change::Copy => {
                let old = range(record.old_address, record.length, target.len())
                    .ok_or_else(|| past_end("copies", record.old_address))?;
                target.copy_within(old, new.start);
            }
            Change::Lzx(stream) => {
                let old = target.get(record.old_address..).unwrap_or_default();
                let reference = &old[..old.len().min(record.length).min(self.window_size)];
                self.decoded.resize(record.length, 0);
                self.decoder.decode(reference, stream, &mut self.decoded)?;
                target[new].copy_from_slice(&self.decoded);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game;
    use crate::storage::{FileStorage, ReadAt};
    use crate::volume::stfs::StfsVolume;
    use crate::volume::Volume;
    use crate::xcontent::{VolumeDescriptor, XContentHeader};
    use std::sync::Arc;

    fn record(old: u32, new: u32, length: u16, compressed: u16) -> Vec<u8> {
        let mut record = Vec::new();
        record.extend_from_slice(&old.to_be_bytes());
        record.extend_from_slice(&new.to_be_bytes());
        record.extend_from_slice(&length.to_be_bytes());
        record.extend_from_slice(&compressed.to_be_bytes());
        record
    }

    #[test]
    fn records_zero_and_copy_in_order_until_the_empty_one() {
        let mut records = record(0, 4, 2, DELTA_RECORD_COPY as u16);
        records.extend(record(0, 0, 2, DELTA_RECORD_ZEROS as u16));
        // The copy above ran first: this one copies what it wrote
        records.extend(record(4, 6, 2, DELTA_RECORD_COPY as u16));
        records.extend(record(0, 0, 0, 0));
        records.extend(record(0, 2, 2, DELTA_RECORD_ZEROS as u16));
        let mut target = *b"abcdefgh";
        let mut patcher = Patcher::new(0x8000).unwrap();
        patcher.apply(&records, &mut target).unwrap();
        assert_eq!(&target, b"\0\0cdabab");
    }

    #[test]
    fn malformed_records_are_refused() {
        let mut patcher = Patcher::new(0x8000).unwrap();
        let mut target = [0u8; 8];
        for records in [
            record(0, 7, 2, DELTA_RECORD_ZEROS as u16),
            record(7, 0, 2, DELTA_RECORD_COPY as u16),
            record(0, 0, 2, 5),
        ] {
            assert!(patcher.apply(&records, &mut target).is_err());
        }
    }

    #[test]
    fn carried_over_pieces_land_at_their_offset() {
        let piece = CarriedOver {
            source: 1,
            size: 3,
            target: 2,
        };
        assert_eq!(piece.start(b"abcde", 6, "bytes").unwrap(), b"\0\0bcd\0");
        assert_eq!(piece.start(b"abcde", 4, "bytes").unwrap(), b"\0\0bc");
        assert!(piece.start(b"abc", 6, "bytes").is_err());
        assert!(piece.start(b"abcde", 1, "bytes").is_err());
    }

    /// Gears of War 3 with its title update 6: env `FREY_TEST_GOW3_BASE` (the game's dump)
    /// and `FREY_TEST_GOW3_TU6` (the update package)
    #[test]
    #[ignore = "needs the game and its title update on the host"]
    fn patches_gow3_with_tu6() {
        let path = |name| std::path::PathBuf::from(std::env::var(name).expect(name));
        let dump = game::open(&path("FREY_TEST_GOW3_BASE")).unwrap().unwrap();
        let volume = dump.open_volume().unwrap();
        let base = Xex::read(volume.open(game::EXECUTABLE).unwrap().as_ref()).unwrap();

        let package: Arc<dyn ReadAt> =
            Arc::new(FileStorage::open(&path("FREY_TEST_GOW3_TU6")).unwrap());
        let header = XContentHeader::read(package.as_ref()).unwrap();
        let VolumeDescriptor::Stfs(descriptor) = header.descriptor else {
            panic!("the update is not an STFS package");
        };
        let update = StfsVolume::open(package, header.header_size, descriptor).unwrap();
        let patch = Xex::read(update.open("default.xexp").unwrap().as_ref()).unwrap();

        let patched = base.apply_patch(&patch).unwrap();
        let info = patched.execution_info().unwrap().unwrap();
        assert_eq!(info.title_id, 0x4D53_08AB);
        assert_eq!(info.version, 0x0000_060B);
        assert_eq!(patched.entry_point().unwrap(), 0x82CF_C648);
        let image = patched.decode_image().unwrap();
        assert_eq!(image.key, "retail");
        assert_eq!(image.data.len(), 0x162_0000);
        // The base's own image passes the same check `apply` made of the updated one
        let base_image = base.decode_image().unwrap().data;
        pages::verify(base.raw(), &base.header, &base_image).unwrap();
    }
}
