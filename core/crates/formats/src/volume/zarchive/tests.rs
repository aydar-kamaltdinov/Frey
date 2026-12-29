// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Synthetic ZArchive wire image independent of the reader.

use super::ZArchiveVolume;
use crate::error::Result;
use crate::storage::MemoryStorage;
use crate::volume::Volume;
use std::sync::Arc;

const BLOCK: usize = 1 << 16;
const GROUP: usize = 16 * BLOCK;
const PREFIX: usize = 32;
const MAIN_START: usize = 5;
const END: usize = GROUP + 13;
const MAIN: &str = "Data/Main.bin";

struct Fixture {
    image: Vec<u8>,
    plain: Vec<u8>,
    index: usize,
    nodes: usize,
    footer: usize,
}

fn fixture() -> Fixture {
    let mut plain: Vec<u8> = (0..END).map(|i| (i / BLOCK + i % 251) as u8).collect();
    plain.resize(GROUP + BLOCK, 0);
    let mut image = vec![0xcc; PREFIX];
    let mut groups = Vec::new();
    for group in plain.chunks(GROUP) {
        groups.extend_from_slice(&((image.len() - PREFIX) as u64).to_be_bytes());
        let mut lengths = [0u16; 16];
        for (i, block) in group.chunks(BLOCK).enumerate() {
            let start = image.len();
            if i == 1 || i == 15 {
                image.extend_from_slice(block);
            } else {
                image.extend(zstd::bulk::compress(block, 1).unwrap());
            }
            lengths[i] = (image.len() - start - 1).try_into().unwrap();
        }
        groups.extend(lengths.into_iter().flat_map(u16::to_be_bytes));
    }
    let data_end = image.len();
    image.resize(data_end.next_multiple_of(8), 0);
    let index = image.len();
    image.extend(groups);
    let names = image.len();
    image.extend_from_slice(b"\x82\x01");
    image.extend([b'Z'; 130]);
    image.extend_from_slice(b"\x04Data\x05Empty\x08Main.bin");
    let nodes = image.len();
    // Node order differs from both the names table and the logical data order.
    let file = 1u32 << 31;
    for row in [
        [file - 1, 1, 2, 0],
        [132, 3, 2, 0],
        [file | 137, END as u32, 0, 0],
        [file | 143, MAIN_START as u32, (END - MAIN_START) as u32, 0],
        [file, 0, MAIN_START as u32, 0],
    ] {
        image.extend(row.into_iter().flat_map(u32::to_be_bytes));
    }
    let footer = image.len();
    for (lo, hi) in [
        (PREFIX, data_end),
        (index, names),
        (names, nodes),
        (nodes, footer),
        (footer, footer),
        (footer, footer),
    ] {
        image.extend((lo as u64).to_be_bytes());
        image.extend(((hi - lo) as u64).to_be_bytes());
    }
    image.extend([0; 32]);
    image.extend(((footer + 144) as u64).to_be_bytes());
    image.extend(0x61bf3a01u32.to_be_bytes());
    image.extend(0x169f52d6u32.to_be_bytes());
    Fixture {
        image,
        plain,
        index,
        nodes,
        footer,
    }
}

fn mount(image: Vec<u8>) -> Result<ZArchiveVolume> {
    ZArchiveVolume::open(Arc::new(MemoryStorage::new(image)))
}

#[test]
fn random_reads_span_raw_compressed_and_group_boundaries() {
    let f = fixture();
    let volume = mount(f.image).unwrap();
    let file = volume.open(r"\dAtA\MAIN.BIN").unwrap();
    assert_eq!(file.len(), (END - MAIN_START) as u64);
    for (start, end) in [
        (GROUP - 9, END),
        (BLOCK - 7, BLOCK + 3),
        (2 * BLOCK - 3, 2 * BLOCK + 7),
        (MAIN_START, END),
        (END, END),
    ] {
        let bytes = file
            .read_vec((start - MAIN_START) as u64, end - start)
            .unwrap();
        assert_eq!(bytes.as_slice(), &f.plain[start..end]);
    }
    assert!(file.read_vec(file.len() - 1, 2).is_err());
    assert!(file.read_vec(u64::MAX, 1).is_err());
}

#[test]
fn directory_names_empty_files_and_case_insensitive_lookup() {
    let f = fixture();
    let volume = mount(f.image).unwrap();
    let long = "Z".repeat(130);
    let entries = volume.read_dir("data").unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].name, "Main.bin");
    assert_eq!(entries[1].name, long);
    let file = volume
        .open(&format!("DATA/{}", long.to_lowercase()))
        .unwrap();
    assert_eq!(
        file.read_vec(0, MAIN_START).unwrap(),
        &f.plain[..MAIN_START]
    );
    let empty = volume.open("empty").unwrap();
    assert!(empty.is_empty());
    empty.read_at(0, &mut []).unwrap();
    assert!(empty.read_vec(0, 1).is_err());
    assert!(volume.open("Data").is_err());
    assert!(volume.read_dir(MAIN).is_err());
    assert!(volume.open("Data/absent").is_err());
}

// A lazy reader may discover damage during lookup or the first affected read.
fn rejects(image: Vec<u8>, offset: usize) {
    let result = mount(image)
        .and_then(|v| v.open(MAIN))
        .and_then(|f| f.read_vec((offset - MAIN_START) as u64, 1));
    assert!(result.is_err());
}

#[test]
fn corrupt_block_offsets_sizes_and_frames_are_rejected() {
    let f = fixture();
    let mut image = f.image.clone();
    image[f.index + 40..f.index + 48].copy_from_slice(&u64::MAX.to_be_bytes());
    rejects(image, GROUP);
    let mut image = f.image.clone();
    image[f.index + 48..f.index + 50].copy_from_slice(&u16::MAX.to_be_bytes());
    rejects(image, GROUP);
    let mut image = f.image;
    image[PREFIX] ^= 1;
    rejects(image, MAIN_START);
}

#[test]
fn malformed_sections_nodes_and_truncated_footer_return_errors() {
    let f = fixture();
    for pos in [
        f.footer + 16,
        f.nodes + 16 + 4,
        f.nodes + 3 * 16,
        f.nodes + 3 * 16 + 4,
    ] {
        let mut image = f.image.clone();
        image[pos..pos + 4].fill(0xff);
        rejects(image, MAIN_START);
    }
    for len in [0, 143, f.image.len() - 1] {
        rejects(f.image[..len].to_vec(), MAIN_START);
    }
}
