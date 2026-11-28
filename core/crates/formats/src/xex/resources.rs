// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Resources embedded in the XEX2 image (key 0x2FF): named address ranges. The resource named
//! after the title id (8 hex digits) is the title's XDBF database (name, icon, achievements).

use super::constants::*;
use crate::bytes::Bytes;
use crate::error::{Error, Result};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resource {
    pub name: String,
    /// Guest address inside the image
    pub address: u32,
    pub size: u32,
}

pub fn parse(data: &[u8]) -> Result<Vec<Resource>> {
    let bytes = Bytes::new(data);
    let body = data
        .get(4..)
        .ok_or_else(|| Error::malformed("resource info without a size"))?;
    if body.len() % RESOURCE_ENTRY_SIZE != 0 {
        return Err(Error::malformed(
            "resource info is not a whole number of entries",
        ));
    }
    (0..body.len() / RESOURCE_ENTRY_SIZE)
        .map(|index| {
            let at = 4 + index * RESOURCE_ENTRY_SIZE;
            Ok(Resource {
                name: bytes.text(at, RESOURCE_NAME_SIZE)?,
                address: bytes.u32_be(at + RESOURCE_NAME_SIZE)?,
                size: bytes.u32_be(at + RESOURCE_NAME_SIZE + 4)?,
            })
        })
        .collect()
}

/// The bytes of `resource` inside an image loaded at `image_base`.
pub fn bytes<'a>(resource: &Resource, image: &'a [u8], image_base: u32) -> Result<&'a [u8]> {
    let offset = resource
        .address
        .checked_sub(image_base)
        .ok_or_else(|| Error::malformed(format!("resource {} below the image", resource.name)))?;
    Bytes::new(image).slice(offset as usize, resource.size as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_named_ranges() {
        let mut data = 20u32.to_be_bytes().to_vec();
        data.extend_from_slice(b"4541007A");
        data.extend_from_slice(&0x8200_0010u32.to_be_bytes());
        data.extend_from_slice(&4u32.to_be_bytes());
        let resources = parse(&data).unwrap();
        assert_eq!(resources[0].name, "4541007A");
        let image = b"................XDBF";
        assert_eq!(bytes(&resources[0], image, 0x8200_0000).unwrap(), b"XDBF");
    }
}
