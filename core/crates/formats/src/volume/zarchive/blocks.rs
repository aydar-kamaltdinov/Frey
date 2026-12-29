// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Logical file bytes. A record locates sixteen independent 64 KiB blocks.
//! Each stored length is encoded minus one. A full-size block is verbatim.

use crate::bytes::Bytes;
use crate::storage::{check_range, ReadAt};
use crate::{Error, Result};
use std::sync::{Arc, Mutex};
use zstd::bulk::Decompressor;

const BLOCK: usize = 1 << 16;
const GROUP: usize = 16;
const RECORD: usize = 8 + 2 * GROUP;

pub(super) struct Blocks {
    data: Arc<dyn ReadAt>,
    index: Vec<u8>,
    length: u64,
    cache: Mutex<Cache>,
}

// One block per mounted volume, shared by small reads and neighbouring files.
// A failed read must invalidate the old block before touching its bytes.
struct Cache {
    number: Option<u64>,
    plain: Vec<u8>,
    compressed: Vec<u8>,
    decoder: Decompressor<'static>,
}

impl Blocks {
    pub(super) fn new(data: Arc<dyn ReadAt>, index: Vec<u8>, length: u64) -> Result<Self> {
        let count = length.div_ceil(BLOCK as u64);
        if index.len() % RECORD != 0 || count > (index.len() / RECORD * GROUP) as u64 {
            return Err(Error::malformed("ZAR block index does not cover the files"));
        }
        let mut end = 0;
        for (i, record) in index.chunks_exact(RECORD).enumerate() {
            let first = (i * GROUP) as u64;
            if first >= count {
                break;
            }
            let record = Bytes::new(record);
            let start = record.u64_be(0)?;
            if start < end || start > data.len() {
                return Err(Error::malformed("invalid ZAR group offset"));
            }
            end = start;
            for j in 0..(count - first).min(GROUP as u64) as usize {
                let size = u64::from(record.u16_be(8 + 2 * j)?) + 1;
                if size > data.len() - end {
                    return Err(Error::malformed("ZAR block outside data section"));
                }
                end += size;
            }
        }
        Ok(Self {
            data,
            index,
            length,
            cache: Mutex::new(Cache {
                number: None,
                plain: vec![0; BLOCK],
                compressed: vec![0; BLOCK],
                decoder: Decompressor::new()?,
            }),
        })
    }

    fn load(&self, n: u64, cache: &mut Cache) -> Result<()> {
        if cache.number == Some(n) {
            return Ok(());
        }
        let number = n as usize;
        let record = Bytes::new(&self.index).sub(number / GROUP * RECORD, RECORD)?;
        let slot = number % GROUP;
        let mut offset = record.u64_be(0)?;
        for j in 0..slot {
            offset += u64::from(record.u16_be(8 + 2 * j)?) + 1;
        }
        let size = usize::from(record.u16_be(8 + 2 * slot)?) + 1;
        cache.number = None;
        if size == BLOCK {
            self.data.read_at(offset, &mut cache.plain)?;
        } else {
            let input = &mut cache.compressed[..size];
            self.data.read_at(offset, input)?;
            let written = cache
                .decoder
                .decompress_to_buffer(input, &mut cache.plain[..])?;
            if written != BLOCK {
                return Err(Error::malformed("short ZAR block"));
            }
        }
        cache.number = Some(n);
        Ok(())
    }
}

impl ReadAt for Blocks {
    fn len(&self) -> u64 {
        self.length
    }

    fn read_at(&self, mut offset: u64, mut buffer: &mut [u8]) -> Result<()> {
        check_range(offset, buffer.len(), self.length)?;
        while !buffer.is_empty() {
            let within = (offset % BLOCK as u64) as usize;
            let n = buffer.len().min(BLOCK - within);
            let mut cache = self.cache.lock().unwrap();
            self.load(offset / BLOCK as u64, &mut cache)?;
            buffer[..n].copy_from_slice(&cache.plain[within..within + n]);
            offset += n as u64;
            buffer = &mut buffer[n..];
        }
        Ok(())
    }
}
