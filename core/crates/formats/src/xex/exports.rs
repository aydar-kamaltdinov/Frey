// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The export table of a module (DLL) image: the security info points at it inside the image.
//! Layout (big-endian words): magic[3] (`48000000 00485645 48000000`), module number[2],
//! version[3], image base >> 16, count, first ordinal, then one offset per ordinal from the
//! image base (0: no export). Seen in Forza Horizon 2's XMediaFacade/SpeechFacade modules.
//! KEY_EXPORTS_BY_NAME adds a little-endian PE export directory. In Kung Fu Strike's
//! HostLoader the three arrays and symbol names use offsets from the directory itself.

use std::collections::BTreeMap;

use super::constants::*;
use crate::bytes::Bytes;
use crate::error::{Error, Result};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Exports {
    pub first_ordinal: u32,
    /// Address of each ordinal from `first_ordinal` on (0: not exported)
    pub addresses: Vec<u32>,
    /// Case-sensitive export name to public ordinal, including aliases.
    pub names: BTreeMap<String, u32>,
}

impl Exports {
    pub fn address(&self, ordinal: u32) -> Option<u32> {
        let index = ordinal.checked_sub(self.first_ordinal)? as usize;
        self.addresses
            .get(index)
            .copied()
            .filter(|&address| address != 0)
    }

    pub fn address_by_name(&self, name: &str) -> Option<u32> {
        self.address(*self.names.get(name)?)
    }
}

/// The table at `table_address` of an image loaded at `image_base`.
pub fn parse(image: &[u8], image_base: u32, table_address: u32) -> Result<Exports> {
    let offset = table_address
        .checked_sub(image_base)
        .ok_or_else(|| Error::malformed("export table below the image"))? as usize;
    let bytes = Bytes::new(image);
    let word = |index: usize| bytes.u32_be(offset + 4 * index);
    if (0..EXPORT_MAGIC.len()).any(|index| word(index).ok() != Some(EXPORT_MAGIC[index])) {
        return Err(Error::malformed("export table without its magic"));
    }
    let base = word(EXPORT_IMAGE_BASE)? << 16;
    let count = word(EXPORT_COUNT)?;
    if count > EXPORT_MAX_COUNT {
        return Err(Error::malformed(format!("{count} exports")));
    }
    let addresses = (0..count as usize)
        .map(|index| {
            Ok(match word(EXPORT_OFFSETS + index)? {
                0 => 0,
                offset => base.wrapping_add(offset),
            })
        })
        .collect::<Result<_>>()?;
    Ok(Exports {
        first_ordinal: word(EXPORT_FIRST_ORDINAL)?,
        addresses,
        ..Exports::default()
    })
}

/// Read the optional header's big-endian (RVA, size) pair. The PE name ordinal
/// array holds zero-based indices into the address array, whose entries are
/// relative to the image. An XEX ordinal table can cover additional ordinals.
pub(super) fn parse_named(
    image: &[u8],
    image_base: u32,
    descriptor: &[u8],
    ordinals: Option<Exports>,
) -> Result<Exports> {
    let header = Bytes::new(descriptor);
    let rva = header.u32_be(0)? as usize;
    let size = header.u32_be(4)? as usize;
    let directory = Bytes::new(image).sub(rva, size)?;
    let first = directory.u32_le(EXPORT_ORDINAL_BASE)?;
    let count = directory.u32_le(EXPORT_FUNCTION_COUNT)?;
    let names = directory.u32_le(EXPORT_NAME_COUNT)?;
    if count > EXPORT_MAX_COUNT
        || names > EXPORT_MAX_COUNT
        || first.checked_add(count.saturating_sub(1)).is_none()
    {
        return Err(Error::malformed("invalid export counts or ordinal range"));
    }
    let array = |field, n: u32, width| {
        let offset = directory.u32_le(field)? as usize;
        if n != 0 && offset < EXPORT_DIRECTORY_SIZE {
            return Err(Error::malformed("export array inside directory header"));
        }
        directory.sub(offset, n as usize * width)
    };
    let functions = array(EXPORT_FUNCTION_TABLE, count, 4)?;
    let pointers = array(EXPORT_NAME_TABLE, names, 4)?;
    let indices = array(EXPORT_ORDINAL_TABLE, names, 2)?;
    let address = |index: usize| -> Result<u32> {
        let target = functions.u32_le(4 * index)?;
        if target == 0 {
            return Ok(0);
        }
        if (rva..rva + size).contains(&(target as usize)) {
            return Err(Error::unsupported("forwarded PE export"));
        }
        image_base
            .checked_add(target)
            .filter(|_| (target as usize) < image.len())
            .ok_or_else(|| Error::malformed("export target outside the image"))
    };
    let mut exports = match ordinals {
        Some(exports) => exports,
        None => Exports {
            first_ordinal: first,
            addresses: (0..count as usize).map(address).collect::<Result<_>>()?,
            ..Exports::default()
        },
    };
    for i in 0..names as usize {
        let index = indices.u16_le(2 * i)?;
        let target = address(index as usize)?;
        let ordinal = first + u32::from(index);
        if exports.address(ordinal) != Some(target) {
            return Err(Error::malformed(
                "named export disagrees with ordinal table",
            ));
        }
        let offset = pointers.u32_le(4 * i)? as usize;
        let tail = directory
            .as_slice()
            .get(offset..)
            .filter(|_| offset >= EXPORT_DIRECTORY_SIZE)
            .ok_or_else(|| Error::malformed("invalid export name offset"))?;
        let end = tail
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| Error::malformed("unterminated export name"))?;
        if end == 0 || !tail[..end].is_ascii() {
            return Err(Error::malformed("invalid export name"));
        }
        let name = std::str::from_utf8(&tail[..end]).expect("ASCII");
        if exports.names.insert(name.to_owned(), ordinal).is_some() {
            return Err(Error::malformed("duplicate export name"));
        }
    }
    Ok(exports)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xex::Xex;

    #[test]
    fn ordinals_map_to_addresses() {
        let words = [
            0x4800_0000,
            0x0048_5645,
            0x4800_0000,
            0,
            0,
            0,
            0,
            0x1400,
            0x8800,
            2,
            1,
            0x5_0388,
            0,
        ];
        let image: Vec<u8> = [0u32; 4]
            .iter()
            .chain(&words)
            .flat_map(|w| w.to_be_bytes())
            .collect();
        let exports = parse(&image, 0x8800_0000, 0x8800_0010).unwrap();
        assert_eq!(exports.address(1), Some(0x8805_0388));
        assert_eq!(exports.address(2), None);
        assert_eq!(exports.address(0), None);
        assert_eq!(exports.address_by_name("First"), None);
    }

    const BASE: u32 = 0x8800_0000;
    const DIRECTORY: usize = 0xC0;
    const SIZE: usize = 0x57;

    fn module(with_ordinals: bool) -> (Xex, Vec<u8>) {
        let mut raw = vec![0; 0x200];
        raw[..4].copy_from_slice(MAGIC);
        let mut put = |at: usize, n: u32| raw[at..at + 4].copy_from_slice(&n.to_be_bytes());
        put(SECURITY_INFO_OFFSET, 0x40);
        put(OPTIONAL_HEADER_COUNT, 2);
        put(OPTIONAL_HEADERS, KEY_IMAGE_BASE_ADDRESS);
        put(OPTIONAL_HEADERS + 4, BASE);
        put(OPTIONAL_HEADERS + 8, KEY_EXPORTS_BY_NAME);
        put(OPTIONAL_HEADERS + 12, 0x28);
        put(0x28, DIRECTORY as u32);
        put(0x2C, SIZE as u32);
        let mut image = vec![0; 0x180];
        if with_ordinals {
            // The native table also exports ordinal 4, absent from the PE array.
            put(0x40 + SECURITY_EXPORT_TABLE, BASE + 0x48);
            let words = [
                EXPORT_MAGIC[0],
                EXPORT_MAGIC[1],
                EXPORT_MAGIC[2],
                0,
                0,
                0,
                0,
                0,
                BASE >> 16,
                4,
                4,
                0x10,
                0x14,
                0,
                0x24,
            ];
            for (dest, word) in image[0x48..].chunks_exact_mut(4).zip(words) {
                dest.copy_from_slice(&word.to_be_bytes());
            }
        }
        let dir = &mut image[DIRECTORY..DIRECTORY + SIZE];
        let words: [u32; 12] = [
            5, 3, 3, 0x28, 0x34, 0x40, // ordinal base, counts and array offsets
            0x14, 0, 0x24, // function RVAs
            0x46, 0x4C, 0x52, // name offsets
        ];
        for (dest, word) in dir[0x10..].chunks_exact_mut(4).zip(words) {
            dest.copy_from_slice(&word.to_le_bytes());
        }
        dir[0x40..0x46].copy_from_slice(&[2, 0, 0, 0, 2, 0]);
        dir[0x46..].copy_from_slice(b"Alias\0First\0Last\0");
        (Xex::parse(raw).unwrap(), image)
    }

    #[test]
    fn named_exports_use_unbiased_indices_and_preserve_ordinal_only_slots() {
        for native in [true, false] {
            let (module, image) = module(native);
            let exports = module.exports(&image).unwrap();
            assert_eq!(exports.address(4), native.then_some(BASE + 0x10));
            assert_eq!(exports.address(5), Some(BASE + 0x14));
            assert_eq!(exports.address(6), None);
            assert_eq!(exports.address(7), Some(BASE + 0x24));
            assert_eq!(exports.address_by_name("Alias"), exports.address(7));
            assert_eq!(exports.address_by_name("First"), exports.address(5));
            assert_eq!(exports.address_by_name("Last"), exports.address(7));
            assert_eq!(exports.address_by_name("first"), None);
        }
    }

    #[test]
    fn malformed_named_exports_never_resolve_to_unrelated_image_data() {
        let (module, image) = module(true);
        assert!(module.exports(&image[..DIRECTORY + SIZE - 1]).is_err());
        for (offset, value) in [
            (0x10, u32::MAX), // wrapping ordinal range
            (0x14, EXPORT_MAX_COUNT + 1),
            (0x18, EXPORT_MAX_COUNT + 1),
            (0x1C, u32::MAX),
            (0x20, SIZE as u32 - 1),
            (0x24, 0),
            (0x30, 0x28),        // disagrees with native ordinal 7
            (0x34, SIZE as u32), // name beyond the directory but inside the image
            (0x38, 0x46),        // duplicate name
            (0x40, 3),           // index outside the function array
            (0x40, 1),           // hole
        ] {
            let mut bad = image.clone();
            let at = DIRECTORY + offset;
            bad[at..at + 4].copy_from_slice(&value.to_le_bytes());
            assert!(module.exports(&bad).is_err(), "offset {offset:#x}");
        }
        let (module, mut image) = self::module(false);
        image[DIRECTORY + SIZE - 1] = b'!';
        assert!(module.exports(&image).is_err());
        image[DIRECTORY + SIZE - 1] = 0;
        image[DIRECTORY + 0x30..DIRECTORY + 0x34].copy_from_slice(&0x180u32.to_le_bytes());
        assert!(module.exports(&image).is_err());
    }
}
