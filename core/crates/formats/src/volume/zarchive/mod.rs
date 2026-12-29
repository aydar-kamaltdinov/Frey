// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! ZArchive v1. The trailer points at the data, block records, names and
//! directory tree, followed by two optional metadata sections. All integers
//! are big endian. See the ZArchive layout in references/README.md.

mod blocks;
#[cfg(test)]
mod tests;

use super::{Entry, EntryKind, Volume};
use crate::bytes::Bytes;
use crate::path;
use crate::storage::{ReadAt, SubStorage};
use crate::{Error, Result};
use std::ops::Range;
use std::sync::Arc;

const MAGIC: u32 = 0x169f_52d6;
const VERSION: u32 = 0x61bf_3a01;
const SECTIONS: usize = 6;
const FOOTER: usize = SECTIONS * 16 + 32 + 8 + 4 + 4;
const NODE_SIZE: usize = 16;
const FILE: u32 = 1 << 31;
const ROOT: u32 = FILE - 1;
// Bound allocations when a library scan encounters a corrupt image on Android.
// Only metadata lives in memory. A 64 MiB block index alone covers over 1 TiB.
const MAX_INDEX_BYTES: u64 = 64 * 1024 * 1024;

struct Node {
    name: String,
    contents: Contents,
}

enum Contents {
    Directory(Range<usize>),
    File { offset: u64, size: u64 },
}

impl Node {
    fn entry(&self) -> Entry {
        let (kind, size) = match self.contents {
            Contents::Directory(_) => (EntryKind::Directory, 0),
            Contents::File { size, .. } => (EntryKind::File, size),
        };
        Entry {
            name: self.name.clone(),
            kind,
            size,
        }
    }
}

pub struct ZArchiveVolume {
    nodes: Vec<Node>,
    data: Arc<dyn ReadAt>,
}

impl ZArchiveVolume {
    pub fn open(storage: Arc<dyn ReadAt>) -> Result<Self> {
        let end = storage
            .len()
            .checked_sub(FOOTER as u64)
            .ok_or_else(|| Error::malformed("missing ZAR footer"))?;
        let raw = storage.read_vec(end, FOOTER)?;
        let footer = Bytes::new(&raw);
        if footer.u32_be(FOOTER - 4)? != MAGIC || footer.u64_be(FOOTER - 16)? != storage.len() {
            return Err(Error::malformed("invalid ZAR footer"));
        }
        if footer.u32_be(FOOTER - 8)? != VERSION {
            return Err(Error::unsupported("ZAR version"));
        }
        let mut sections = [(0, 0); SECTIONS];
        let mut previous_end = 0;
        for (i, section) in sections.iter_mut().enumerate() {
            let start = footer.u64_be(i * 16)?;
            let size = footer.u64_be(i * 16 + 8)?;
            if start > end || size > end - start || (size != 0 && start < previous_end) {
                return Err(Error::malformed("overlapping or truncated ZAR section"));
            }
            if size != 0 {
                previous_end = start + size;
            }
            *section = (start, size);
        }
        let [(base, bytes), index, names, tree, _, _] = sections;
        if index.1 + names.1 + tree.1 > MAX_INDEX_BYTES
            || tree.1 == 0
            || tree.1 % NODE_SIZE as u64 != 0
        {
            return Err(Error::malformed("invalid ZAR index size"));
        }
        let load = |(offset, size): (u64, u64)| storage.read_vec(offset, size as usize);
        let (nodes, length) = parse_tree(&load(tree)?, &load(names)?)?;
        let records = load(index)?;
        let section = Arc::new(SubStorage::new(storage, base, bytes)?);
        let data = Arc::new(blocks::Blocks::new(section, records, length)?);
        Ok(Self { nodes, data })
    }

    fn children(&self, node: &Node) -> Option<&[Node]> {
        match &node.contents {
            Contents::Directory(range) => Some(&self.nodes[range.clone()]),
            Contents::File { .. } => None,
        }
    }

    fn find(&self, name: &str) -> Option<&Node> {
        let mut node = self.nodes.first()?;
        for component in path::components(name) {
            node = self
                .children(node)?
                .iter()
                .find(|child| path::same_name(&child.name, component))?;
        }
        Some(node)
    }
}

impl Volume for ZArchiveVolume {
    fn read_dir(&self, path: &str) -> Result<Vec<Entry>> {
        let nodes = self
            .find(path)
            .and_then(|n| self.children(n))
            .ok_or_else(|| Error::NotFound(path.into()))?;
        let mut entries: Vec<_> = nodes.iter().map(Node::entry).collect();
        entries.sort_by_cached_key(|e| e.name.to_ascii_lowercase());
        Ok(entries)
    }

    fn open(&self, path: &str) -> Result<Arc<dyn ReadAt>> {
        let Some(Node {
            contents: Contents::File { offset, size },
            ..
        }) = self.find(path)
        else {
            return Err(Error::NotFound(path.into()));
        };
        Ok(Arc::new(SubStorage::new(
            self.data.clone(),
            *offset,
            *size,
        )?))
    }

    fn entry(&self, name: &str) -> Result<Option<Entry>> {
        Ok(self
            .find(name)
            .filter(|n| !n.name.is_empty())
            .map(Node::entry))
    }
}

fn parse_tree(tree: &[u8], names: &[u8]) -> Result<(Vec<Node>, u64)> {
    let count = tree.len() / NODE_SIZE;
    let mut nodes = Vec::with_capacity(count);
    let mut length = 0;
    let mut name_bytes = 0u64;
    for (i, record) in tree.chunks_exact(NODE_SIZE).enumerate() {
        let record = Bytes::new(record);
        let tag = record.u32_be(0)?;
        let name = if i == 0 {
            if tag != ROOT {
                return Err(Error::malformed("invalid ZAR root"));
            }
            String::new()
        } else {
            let name = decode_name(Bytes::new(names), (tag & !FILE) as usize)?;
            name_bytes += name.len() as u64;
            if name_bytes > MAX_INDEX_BYTES {
                return Err(Error::malformed("ZAR names too large"));
            }
            name
        };
        let a = record.u32_be(4)?;
        let b = record.u32_be(8)?;
        let contents = if tag & FILE != 0 {
            // The final word pairs the high halves of two 48-bit fields.
            let offset = u64::from(a) | (u64::from(record.u16_be(14)?) << 32);
            let size = u64::from(b) | (u64::from(record.u16_be(12)?) << 32);
            length = length.max(offset + size);
            Contents::File { offset, size }
        } else {
            if u64::from(a) + u64::from(b) > count as u64 {
                return Err(Error::malformed("invalid ZAR child range"));
            }
            Contents::Directory(a as usize..a as usize + b as usize)
        };
        nodes.push(Node { name, contents });
    }
    // Prove it is a tree before exposing ranges to the guest. Iterative so
    // neither the stack nor the work grows with a malicious cycle.
    let mut seen = vec![false; count];
    seen[0] = true;
    let mut pending = vec![0];
    while let Some(index) = pending.pop() {
        if let Contents::Directory(children) = &nodes[index].contents {
            for child in children.clone() {
                if std::mem::replace(&mut seen[child], true) {
                    return Err(Error::malformed("repeated ZAR child"));
                }
                pending.push(child);
            }
        }
    }
    if seen.contains(&false) {
        return Err(Error::malformed("unreachable ZAR entry"));
    }
    Ok((nodes, length))
}

fn decode_name(names: Bytes<'_>, at: usize) -> Result<String> {
    let first = names.u8(at)?;
    let (prefix, length) = if first < 0x80 {
        (1, usize::from(first))
    } else {
        (
            2,
            usize::from(first & 0x7f) | (usize::from(names.u8(at + 1)?) << 7),
        )
    };
    let bytes = names.slice(at + prefix, length)?;
    if matches!(bytes, b"" | b"." | b"..") || bytes.iter().any(|b| matches!(b, b'/' | b'\\' | 0)) {
        return Err(Error::malformed("invalid ZAR entry name"));
    }
    if let Ok(name) = std::str::from_utf8(bytes) {
        return Ok(name.to_owned());
    }
    // Archives may use Windows-1252 instead of UTF-8.
    const C1: [char; 32] = [
        '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8d}', 'Ž',
        '\u{8f}', '\u{90}', '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9d}',
        'ž', 'Ÿ',
    ];
    Ok(bytes
        .iter()
        .map(|&b| match b {
            0x80..=0x9f => C1[usize::from(b - 0x80)],
            _ => char::from(b),
        })
        .collect())
}
