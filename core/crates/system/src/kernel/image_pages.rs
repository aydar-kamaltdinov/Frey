// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Image protection bits for KeGetImagePageTableEntry. XEX page descriptors
//! cover the whole image, including its headers and gaps between PE sections.

use std::collections::BTreeMap;

use frey_formats::bytes::Bytes;
use frey_formats::xex::constants::{
    PAGE_DESCRIPTOR_INFO_BITS, PAGE_DESCRIPTOR_SIZE, SECURITY_PAGES, SECURITY_PAGE_COUNT,
};
use frey_formats::xex::Xex;

use crate::memory::map::{PAGE_SIZE, SIZE_64K};

#[derive(Default)]
pub(crate) struct ImagePages {
    images: BTreeMap<u32, Image>,
}

struct Image {
    page_size: u32,
    flags: Vec<u8>,
}

impl ImagePages {
    /// Keep a byte per image page. Missing or inconsistent descriptors give
    /// no answer, even if an earlier image had occupied the same base.
    pub(crate) fn register(&mut self, xex: &Xex, base: u32, size: u32) {
        self.images.remove(&base);
        if let Some(image) = Image::read(xex, size) {
            self.images.insert(base, image);
        }
    }

    pub(crate) fn flags(&self, address: u32) -> Option<u32> {
        let (&base, image) = self.images.range(..=address).next_back()?;
        let page = (address - base) / image.page_size;
        let flags = *image.flags.get(page as usize)?;
        (flags != 0).then_some(u32::from(flags))
    }
}

impl Image {
    fn read(xex: &Xex, size: u32) -> Option<Self> {
        let security = Bytes::new(xex.raw().get(xex.header.security_offset as usize..)?);
        let count = security.u32_be(SECURITY_PAGE_COUNT).ok()? as usize;
        let descriptors = security
            .slice(SECURITY_PAGES, count.checked_mul(PAGE_DESCRIPTOR_SIZE)?)
            .ok()?
            .chunks_exact(PAGE_DESCRIPTOR_SIZE);
        // Same page-size rule as frey_formats::xex::pages. Validate the
        // full extent before expanding any run from an untrusted header.
        let pages = descriptors.clone().try_fold(0u32, |total, record| {
            total.checked_add(Bytes::new(record).u32_be(0).ok()? >> PAGE_DESCRIPTOR_INFO_BITS)
        })?;
        let page_size = [SIZE_64K, PAGE_SIZE]
            .into_iter()
            .find(|width| pages != 0 && pages.checked_mul(*width) == Some(size))?;
        let mut flags = Vec::with_capacity(pages as usize);
        for record in descriptors {
            let word = Bytes::new(record).u32_be(0).ok()?;
            let length = word >> PAGE_DESCRIPTOR_INFO_BITS;
            // RuntimeHost 822F7C70..822F7CB4 encodes execute/read, read/write
            // and read-only as 3, 6 and 7. XEX Info values follow the .text,
            // .data and .rdata runs in HostLoader, RuntimeHost and NetCF.
            let protection = match word & ((1 << PAGE_DESCRIPTOR_INFO_BITS) - 1) {
                1 => 3,
                2 => 6,
                3 => 7,
                _ => 0,
            };
            flags.resize(flags.len() + length as usize, protection);
        }
        Some(Self { page_size, flags })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_formats::xex::constants::{MAGIC, SECURITY_INFO_OFFSET};

    fn xex(runs: &[(u32, u32)]) -> Xex {
        const SECURITY: usize = 0x20;
        let start = SECURITY + SECURITY_PAGES;
        let mut raw = vec![0; start + runs.len() * PAGE_DESCRIPTOR_SIZE];
        raw[..4].copy_from_slice(MAGIC);
        let mut put = |at: usize, n: u32| raw[at..at + 4].copy_from_slice(&n.to_be_bytes());
        put(SECURITY_INFO_OFFSET, SECURITY as u32);
        put(SECURITY + SECURITY_PAGE_COUNT, runs.len() as u32);
        for (i, &(pages, info)) in runs.iter().enumerate() {
            put(
                start + i * PAGE_DESCRIPTOR_SIZE,
                (pages << PAGE_DESCRIPTOR_INFO_BITS) | info,
            );
        }
        Xex::parse(raw).unwrap()
    }

    #[test]
    fn resolves_image_runs_and_stops_at_the_end_of_each_module() {
        let mut pages = ImagePages::default();
        let base = 0x8200_0000;
        let other = 0x9000_0000;
        pages.register(&xex(&[(1, 3), (2, 1), (1, 2)]), base, 4 * SIZE_64K);
        pages.register(&xex(&[(1, 1), (1, 2)]), other, 2 * PAGE_SIZE);
        assert_eq!(pages.flags(base - 1), None);
        assert_eq!(pages.flags(base), Some(7));
        assert_eq!(pages.flags(base + SIZE_64K), Some(3));
        assert_eq!(pages.flags(base + 3 * SIZE_64K - 1), Some(3));
        assert_eq!(pages.flags(base + 3 * SIZE_64K), Some(6));
        assert_eq!(pages.flags(base + 4 * SIZE_64K), None);
        assert_eq!(pages.flags(other + PAGE_SIZE - 1), Some(3));
        assert_eq!(pages.flags(other + PAGE_SIZE), Some(6));
        assert_eq!(pages.flags(other + 2 * PAGE_SIZE), None);
    }

    #[test]
    fn unknown_protection_and_invalid_replacements_cannot_supply_flags() {
        let mut pages = ImagePages::default();
        let base = 0x8200_0000;
        pages.register(&xex(&[(1, 0), (1, 2)]), base, 2 * SIZE_64K);
        assert_eq!(pages.flags(base), None);
        assert_eq!(pages.flags(base + SIZE_64K), Some(6));
        pages.register(&xex(&[(1, 3)]), base, 2 * SIZE_64K);
        assert_eq!(pages.flags(base + SIZE_64K), None);
        let image = xex(&[(1, 1)]);
        let mut raw = image.raw().to_vec();
        raw.pop();
        pages.register(&Xex::parse(raw).unwrap(), base, SIZE_64K);
        assert_eq!(pages.flags(base), None);
    }
}
