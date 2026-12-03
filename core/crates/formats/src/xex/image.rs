// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Turning the XEX2 payload into the PE image the loader maps: decrypt, then decompress.
//!
//! - Encryption: the payload after `pe_data_offset` is one AES-128-CBC stream (IV = 0) under
//!   the file key; the file key is the security info's key decrypted (AES-ECB) with the retail
//!   or devkit key-encryption key ([`super::keys`]).
//! - Compression "basic": runs of (copy N bytes, append M zeros).
//! - Compression "normal": a chain of blocks, each starting with the size and SHA-1 of the next
//!   one, holding u16-length-prefixed LZX chunks of one 32 KiB frame each.
//!
//! The right key is the one whose result starts with the PE `MZ` signature; hashes are not
//! checked (that is the console's protection, not part of running the code).

use aes::cipher::{BlockDecrypt, BlockDecryptMut, KeyInit, KeyIvInit};
use aes::Aes128;

use super::constants::*;
use super::header::{Compression, XexHeader};
use super::keys;
use crate::bytes::Bytes;
use crate::error::{Error, Result};

#[derive(Clone, Debug)]
pub struct DecodedImage {
    pub data: Vec<u8>,
    /// Which key-encryption key worked: "retail", "devkit" or "none" (not encrypted)
    pub key: &'static str,
}

/// Decodes the PE image of an XEX file held in `raw`.
pub fn decode(raw: &[u8], header: &XexHeader) -> Result<DecodedImage> {
    let format = header.file_format(raw)?;
    let security = header.security_info(raw)?;
    if security.image_size == 0 || security.image_size > MAX_IMAGE_SIZE {
        return Err(Error::malformed(format!(
            "image size {:#x}",
            security.image_size
        )));
    }
    let payload = raw
        .get(header.pe_data_offset as usize..)
        .ok_or_else(|| Error::malformed("PE data offset past the end of the file"))?;
    let image_size = security.image_size as usize;

    if !format.encrypted {
        let data = decompress(payload, &format.compression, image_size)?;
        return checked(data, "none");
    }
    let mut last_error = Error::malformed("no key produced a PE image");
    for (name, kek) in keys::CANDIDATES {
        let file_key = decrypt_key(&kek, &security.encrypted_file_key);
        let plain = decrypt_payload(payload, &file_key);
        match decompress(&plain, &format.compression, image_size)
            .and_then(|data| checked(data, name))
        {
            Ok(image) => return Ok(image),
            Err(error) => last_error = error,
        }
    }
    Err(last_error)
}

fn checked(data: Vec<u8>, key: &'static str) -> Result<DecodedImage> {
    if data.starts_with(PE_DOS_MAGIC) {
        Ok(DecodedImage { data, key })
    } else {
        Err(Error::malformed(
            "decoded image does not start with a PE header",
        ))
    }
}

pub(super) fn decrypt_key(
    kek: &[u8; AES_KEY_SIZE],
    encrypted: &[u8; AES_KEY_SIZE],
) -> [u8; AES_KEY_SIZE] {
    let cipher = Aes128::new(kek.into());
    let mut block = (*encrypted).into();
    cipher.decrypt_block(&mut block);
    block.into()
}

/// AES-128-CBC with a zero IV over the whole payload; a trailing partial block stays as is.
pub(super) fn decrypt_payload(payload: &[u8], key: &[u8; AES_KEY_SIZE]) -> Vec<u8> {
    let mut data = payload.to_vec();
    let whole = data.len() - data.len() % AES_BLOCK_SIZE;
    let iv = [0u8; AES_BLOCK_SIZE];
    let mut cipher = cbc::Decryptor::<Aes128>::new(key.into(), &iv.into());
    for block in data[..whole].chunks_exact_mut(AES_BLOCK_SIZE) {
        cipher.decrypt_block_mut(block.into());
    }
    data
}

fn decompress(data: &[u8], compression: &Compression, image_size: usize) -> Result<Vec<u8>> {
    match compression {
        Compression::None => data
            .get(..image_size)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| Error::malformed("uncompressed payload shorter than the image")),
        Compression::Basic(blocks) => basic(data, blocks, image_size),
        Compression::Normal {
            window_size,
            first_block_size,
        } => lzx(data, *window_size, *first_block_size, image_size),
        Compression::Delta { .. } => {
            Err(Error::unsupported("a delta patch has no image of its own"))
        }
    }
}

fn basic(data: &[u8], blocks: &[(u32, u32)], image_size: usize) -> Result<Vec<u8>> {
    let mut image = Vec::with_capacity(image_size);
    let mut position = 0usize;
    for &(copy, zeros) in blocks {
        let end = position + copy as usize;
        let chunk = data
            .get(position..end)
            .ok_or_else(|| Error::malformed("basic-compressed block past the payload"))?;
        image.extend_from_slice(chunk);
        image.resize(image.len() + zeros as usize, 0);
        if image.len() > image_size {
            return Err(Error::malformed(
                "basic-compressed blocks exceed the image size",
            ));
        }
        position = end;
    }
    image.resize(image_size, 0);
    Ok(image)
}

/// The LZX window of `size` bytes (32 KiB to 16 MiB)
pub fn window(size: u32) -> Result<lzxd::WindowSize> {
    use lzxd::WindowSize::*;
    Ok(match size {
        0x8000 => KB32,
        0x1_0000 => KB64,
        0x2_0000 => KB128,
        0x4_0000 => KB256,
        0x8_0000 => KB512,
        0x10_0000 => MB1,
        0x20_0000 => MB2,
        0x40_0000 => MB4,
        0x80_0000 => MB8,
        0x100_0000 => MB16,
        other => return Err(Error::unsupported(format!("LZX window {other:#x}"))),
    })
}

fn lzx(data: &[u8], window_size: u32, first_block_size: u32, image_size: usize) -> Result<Vec<u8>> {
    let mut decoder = lzxd::Lzxd::new(window(window_size)?);
    let mut image = Vec::with_capacity(image_size);
    let mut position = 0usize;
    let mut block_size = first_block_size as usize;
    while block_size != 0 {
        let block = data
            .get(position..position + block_size)
            .map(Bytes::new)
            .ok_or_else(|| Error::malformed("LZX block past the payload"))?;
        let next_size = block.u32_be(0)? as usize;
        let mut chunk_at = LZX_BLOCK_HEADER_SIZE;
        loop {
            let length = block.u16_be(chunk_at)? as usize;
            chunk_at += LZX_CHUNK_LENGTH_SIZE;
            if length == 0 {
                break;
            }
            let chunk = block.slice(chunk_at, length)?;
            chunk_at += length;
            let expected = LZX_FRAME_SIZE.min(image_size - image.len());
            if expected == 0 {
                return Err(Error::malformed("LZX data continues past the image size"));
            }
            let frame = decoder
                .decompress_next(chunk, expected)
                .map_err(|error| Error::malformed(format!("LZX: {error}")))?;
            image.extend_from_slice(frame);
        }
        position += block_size;
        block_size = next_size;
    }
    if image.len() != image_size {
        return Err(Error::malformed(format!(
            "LZX produced {:#x} bytes, image is {image_size:#x}",
            image.len()
        )));
    }
    Ok(image)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aes::cipher::{BlockEncrypt, BlockEncryptMut};

    #[test]
    fn basic_runs_copy_then_zero_fill() {
        let image = basic(b"MZab", &[(2, 2), (2, 0)], 8).unwrap();
        assert_eq!(image, b"MZ\0\0ab\0\0");
        assert!(basic(b"MZ", &[(4, 0)], 8).is_err());
    }

    #[test]
    fn decrypts_the_file_key_and_a_cbc_payload() {
        let file_key = [7u8; 16];
        let mut wrapped = file_key.into();
        Aes128::new(&keys::RETAIL.into()).encrypt_block(&mut wrapped);
        let wrapped: [u8; 16] = wrapped.into();
        assert_eq!(decrypt_key(&keys::RETAIL, &wrapped), file_key);

        let plain = *b"MZ--------------second block....";
        let mut encrypted = plain;
        let mut cipher = cbc::Encryptor::<Aes128>::new(&file_key.into(), &[0u8; 16].into());
        for block in encrypted.chunks_exact_mut(16) {
            cipher.encrypt_block_mut(block.into());
        }
        assert_eq!(decrypt_payload(&encrypted, &file_key), plain);
    }

    #[test]
    fn rejects_unknown_lzx_windows() {
        assert!(window(0x1234).is_err());
    }
}
