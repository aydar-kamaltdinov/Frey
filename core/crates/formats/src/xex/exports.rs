// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The export table of a module (DLL) image: the security info points at it inside the image.
//! Layout (big-endian words): magic[3] (`48000000 00485645 48000000`), module number[2],
//! version[3], image base >> 16, count, first ordinal, then one offset per ordinal from the
//! image base (0: no export). Seen in Forza Horizon 2's XMediaFacade/SpeechFacade modules.

use super::constants::*;
use crate::bytes::Bytes;
use crate::error::{Error, Result};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Exports {
    pub first_ordinal: u32,
    /// Address of each ordinal from `first_ordinal` on (0: not exported)
    pub addresses: Vec<u32>,
}

impl Exports {
    pub fn address(&self, ordinal: u32) -> Option<u32> {
        let index = ordinal.checked_sub(self.first_ordinal)? as usize;
        self.addresses
            .get(index)
            .copied()
            .filter(|&address| address != 0)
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
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
    }
}
