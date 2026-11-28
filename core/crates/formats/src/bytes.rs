// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Bounds-checked field access over byte slices.
//!
//! Xbox 360 formats are big-endian, with a few little-endian exceptions (GDFX, some STFS
//! fields), so both byte orders are spelled out at every call site.

use crate::error::{Error, Result};

/// A read-only view of a parsed structure; every accessor checks bounds.
#[derive(Clone, Copy)]
pub struct Bytes<'a> {
    data: &'a [u8],
}

impl<'a> Bytes<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn as_slice(&self) -> &'a [u8] {
        self.data
    }

    pub fn slice(&self, offset: usize, length: usize) -> Result<&'a [u8]> {
        offset
            .checked_add(length)
            .and_then(|end| self.data.get(offset..end))
            .ok_or_else(|| {
                Error::malformed(format!(
                    "field at {offset:#x}+{length:#x} past the end ({:#x} bytes)",
                    self.data.len()
                ))
            })
    }

    pub fn sub(&self, offset: usize, length: usize) -> Result<Bytes<'a>> {
        self.slice(offset, length).map(Bytes::new)
    }

    fn array<const N: usize>(&self, offset: usize) -> Result<[u8; N]> {
        let mut out = [0; N];
        out.copy_from_slice(self.slice(offset, N)?);
        Ok(out)
    }

    pub fn u8(&self, offset: usize) -> Result<u8> {
        Ok(self.array::<1>(offset)?[0])
    }

    pub fn u16_be(&self, offset: usize) -> Result<u16> {
        self.array(offset).map(u16::from_be_bytes)
    }

    pub fn u16_le(&self, offset: usize) -> Result<u16> {
        self.array(offset).map(u16::from_le_bytes)
    }

    pub fn u24_be(&self, offset: usize) -> Result<u32> {
        let [a, b, c] = self.array(offset)?;
        Ok(u32::from_be_bytes([0, a, b, c]))
    }

    pub fn u24_le(&self, offset: usize) -> Result<u32> {
        let [a, b, c] = self.array(offset)?;
        Ok(u32::from_le_bytes([a, b, c, 0]))
    }

    pub fn u32_be(&self, offset: usize) -> Result<u32> {
        self.array(offset).map(u32::from_be_bytes)
    }

    pub fn u32_le(&self, offset: usize) -> Result<u32> {
        self.array(offset).map(u32::from_le_bytes)
    }

    pub fn u64_be(&self, offset: usize) -> Result<u64> {
        self.array(offset).map(u64::from_be_bytes)
    }

    /// UTF-16BE text in a fixed-size field, cut at the first NUL.
    pub fn utf16_be(&self, offset: usize, length: usize) -> Result<String> {
        let raw = self.slice(offset, length)?;
        let units: Vec<u16> = raw
            .chunks_exact(2)
            .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
            .take_while(|&unit| unit != 0)
            .collect();
        Ok(String::from_utf16_lossy(&units))
    }

    /// ASCII/UTF-8 text in a fixed-size field, cut at the first NUL.
    pub fn text(&self, offset: usize, length: usize) -> Result<String> {
        let raw = self.slice(offset, length)?;
        let end = raw.iter().position(|&byte| byte == 0).unwrap_or(raw.len());
        Ok(String::from_utf8_lossy(&raw[..end]).into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_both_byte_orders() {
        let bytes = Bytes::new(&[0x12, 0x34, 0x56, 0x78]);
        assert_eq!(bytes.u32_be(0).unwrap(), 0x1234_5678);
        assert_eq!(bytes.u32_le(0).unwrap(), 0x7856_3412);
        assert_eq!(bytes.u24_be(1).unwrap(), 0x34_5678);
        assert_eq!(bytes.u24_le(1).unwrap(), 0x78_5634);
    }

    #[test]
    fn rejects_fields_past_the_end() {
        let bytes = Bytes::new(&[0; 3]);
        assert!(bytes.u32_be(0).is_err());
        assert!(bytes.slice(usize::MAX, 2).is_err());
    }

    #[test]
    fn utf16_text_stops_at_nul() {
        let bytes = Bytes::new(&[0, b'N', 0, b'F', 0, 0, 0, b'X']);
        assert_eq!(bytes.utf16_be(0, 8).unwrap(), "NF");
    }
}
