// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! A minimal PNG writer for frames and captures: 8-bit RGBA, no compression (zlib "stored"
//! blocks), so it needs no dependencies. Files are large but exact.

const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
const BIT_DEPTH: u8 = 8;
const COLOR_TYPE_RGBA: u8 = 6;
/// Per-row filter byte: no filtering.
const FILTER_NONE: u8 = 0;
/// Largest zlib stored block.
const MAX_STORED_BLOCK: usize = 0xffff;
/// zlib header for deflate with a 32 KiB window and no preset dictionary.
const ZLIB_HEADER: [u8; 2] = [0x78, 0x01];

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    const MODULO: u32 = 65_521;
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in bytes {
        a = (a + u32::from(byte)) % MODULO;
        b = (b + a) % MODULO;
    }
    (b << 16) | a
}

fn chunk(output: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    output.extend((data.len() as u32).to_be_bytes());
    let mut checked = kind.to_vec();
    checked.extend(data);
    output.extend(&checked);
    output.extend(crc32(&checked).to_be_bytes());
}

/// Encodes `rgba` (`width * height * 4` bytes) as a PNG file.
pub fn encode(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let row_bytes = width as usize * 4;
    let raw: Vec<u8> = rgba
        .chunks(row_bytes)
        .flat_map(|row| std::iter::once(FILTER_NONE).chain(row.iter().copied()))
        .collect();

    let mut zlib = ZLIB_HEADER.to_vec();
    let blocks: Vec<&[u8]> = raw.chunks(MAX_STORED_BLOCK).collect();
    for (index, block) in blocks.iter().enumerate() {
        let last = u8::from(index + 1 == blocks.len());
        let length = block.len() as u16;
        zlib.push(last);
        zlib.extend(length.to_le_bytes());
        zlib.extend((!length).to_le_bytes());
        zlib.extend(*block);
    }
    zlib.extend(adler32(&raw).to_be_bytes());

    let mut header = width.to_be_bytes().to_vec();
    header.extend(height.to_be_bytes());
    header.extend([BIT_DEPTH, COLOR_TYPE_RGBA, 0, 0, 0]);

    let mut png = SIGNATURE.to_vec();
    chunk(&mut png, b"IHDR", &header);
    chunk(&mut png, b"IDAT", &zlib);
    chunk(&mut png, b"IEND", &[]);
    png
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_of_the_iend_chunk_type() {
        assert_eq!(crc32(b"IEND"), 0xae42_6082);
    }

    #[test]
    fn adler32_of_wikipedia() {
        assert_eq!(adler32(b"Wikipedia"), 0x11e6_0398);
    }

    #[test]
    fn encoded_image_starts_with_signature_and_header() {
        let png = encode(2, 1, &[0; 8]);
        assert_eq!(&png[..8], SIGNATURE);
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(&png[16..20], 2u32.to_be_bytes());
    }
}
