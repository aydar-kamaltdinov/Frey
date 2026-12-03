// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The page hashes of an XEX2 image: [`verify`] tells whether a decoded image is the one its
//! headers were made for. Loading a game does not ask (the console's protection is not part
//! of running the code); a title update does, of the image its patch produced.
//!
//! Layout (xkelib `keXexInfo.h`): `XEX_SECURITY_INFO` holds `ImageHash` and, at its end, the
//! number of `HV_PAGE_INFO` descriptors that follow it; a descriptor is a u32 (a number of
//! pages in its high 28 bits, 4 bits of page protection) and a SHA-1.
//!
//! The chain (found on Gears of War 3, 347 descriptors): the descriptors cover the image in
//! order; SHA-1(the bytes a descriptor covers, then the descriptor itself) is `ImageHash` for
//! the first descriptor and, for each next one, the SHA-1 held by the descriptor before it.
//! A page is the image's size divided by the pages described: 64 KiB or 4 KiB.

use sha1::{Digest, Sha1};

use super::constants::*;
use super::header::XexHeader;
use crate::bytes::Bytes;
use crate::error::{Error, Result};

const PAGE_SIZES: [usize; 2] = [0x1_0000, 0x1000];

/// Checks `image` against the page hashes in the headers `raw`.
pub fn verify(raw: &[u8], header: &XexHeader, image: &[u8]) -> Result<()> {
    let security = Bytes::new(raw);
    let base = header.security_offset as usize;
    let count = security.u32_be(base + SECURITY_PAGE_COUNT)? as usize;
    let descriptors = security.slice(
        base + SECURITY_PAGES,
        count
            .checked_mul(PAGE_DESCRIPTOR_SIZE)
            .ok_or_else(|| Error::malformed("page descriptor count"))?,
    )?;
    let pages_of = |descriptor: &[u8]| -> Result<usize> {
        Ok((Bytes::new(descriptor).u32_be(0)? >> PAGE_DESCRIPTOR_INFO_BITS) as usize)
    };
    let mut pages = 0;
    for descriptor in descriptors.chunks_exact(PAGE_DESCRIPTOR_SIZE) {
        pages += pages_of(descriptor)?;
    }
    let page_size = PAGE_SIZES
        .into_iter()
        .find(|size| pages.checked_mul(*size) == Some(image.len()))
        .ok_or_else(|| {
            Error::malformed(format!(
                "{pages} pages described for an image of {:#x} bytes",
                image.len()
            ))
        })?;

    let mut expected = security.slice(base + SECURITY_IMAGE_HASH, SHA1_SIZE)?;
    let mut rest = image;
    for (index, descriptor) in descriptors.chunks_exact(PAGE_DESCRIPTOR_SIZE).enumerate() {
        let (covered, after) = rest.split_at(pages_of(descriptor)? * page_size);
        let digest = Sha1::new().chain_update(covered).chain_update(descriptor);
        if digest.finalize().as_slice() != expected {
            return Err(Error::malformed(format!(
                "image pages at {:#x} (descriptor {index}) do not have their SHA-1",
                image.len() - rest.len()
            )));
        }
        expected = &descriptor[PAGE_DESCRIPTOR_DIGEST..];
        rest = after;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Headers with the security info at 0 describing `image` as two runs of 4 KiB pages
    fn headers(image: &[u8], first_pages: u32, second_pages: u32) -> (Vec<u8>, XexHeader) {
        let split = first_pages as usize * 0x1000;
        let mut second = (second_pages << PAGE_DESCRIPTOR_INFO_BITS)
            .to_be_bytes()
            .to_vec();
        second.extend_from_slice(&[0; SHA1_SIZE]);
        let second_digest = Sha1::new()
            .chain_update(&image[split..])
            .chain_update(&second)
            .finalize();
        let mut first = (first_pages << PAGE_DESCRIPTOR_INFO_BITS | 3)
            .to_be_bytes()
            .to_vec();
        first.extend_from_slice(&second_digest);
        let image_hash = Sha1::new()
            .chain_update(&image[..split])
            .chain_update(&first)
            .finalize();
        let mut raw = vec![0; SECURITY_PAGES];
        raw[SECURITY_IMAGE_HASH..][..SHA1_SIZE].copy_from_slice(&image_hash);
        raw[SECURITY_PAGE_COUNT..][..4].copy_from_slice(&2u32.to_be_bytes());
        raw.extend(first);
        raw.extend(second);
        let header = XexHeader {
            module_flags: 0,
            pe_data_offset: 0,
            security_offset: 0,
            optional: Vec::new(),
        };
        (raw, header)
    }

    #[test]
    fn a_changed_byte_or_size_is_found() {
        let mut image: Vec<u8> = (0..0x3000u32).map(|index| (index / 7) as u8).collect();
        let (raw, header) = headers(&image, 1, 2);
        verify(&raw, &header, &image).unwrap();
        image[0x2FFF] ^= 1;
        let error = verify(&raw, &header, &image).unwrap_err().to_string();
        assert!(error.contains("0x1000 (descriptor 1)"), "{error}");
        assert!(verify(&raw, &header, &image[..0x2000]).is_err());
    }
}
