// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The metadata record handed to Kotlin, read there with `DataInputStream`
//! (`library/MetadataRecord.kt` mirrors this layout; change both together).
//!
//! Big-endian: `u8 status`, then
//! - `STATUS_GAME`: `u32 title id, u32 media id, u8 disc, u8 discs, text title, u8 name source,
//!   text format, bytes icon, text note`;
//! - `STATUS_NOT_A_GAME`: nothing (update, save, other package);
//! - `STATUS_ERROR`: `text message`;
//! - `STATUS_DLC`: `u32 title id, text display name` (a marketplace package of that game).
//!
//! `text` and `bytes` are a u32 length followed by UTF-8 / raw bytes.

use frey_formats::game::{GameMetadata, NameSource};
use frey_formats::xcontent::XContentHeader;

pub const STATUS_GAME: u8 = 0;
pub const STATUS_NOT_A_GAME: u8 = 1;
pub const STATUS_ERROR: u8 = 2;
pub const STATUS_DLC: u8 = 3;

pub const NAME_FROM_PACKAGE: u8 = 0;
pub const NAME_FROM_TITLE_RESOURCE: u8 = 1;
pub const NAME_FROM_FILE: u8 = 2;

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
    out.extend_from_slice(bytes);
}

pub fn game(metadata: &GameMetadata, format: &str) -> Vec<u8> {
    let mut out = vec![STATUS_GAME];
    out.extend_from_slice(&metadata.title_id.to_be_bytes());
    out.extend_from_slice(&metadata.media_id.to_be_bytes());
    out.push(metadata.disc_number);
    out.push(metadata.disc_count);
    put_bytes(&mut out, metadata.title.as_bytes());
    out.push(match metadata.name_source {
        NameSource::PackageHeader => NAME_FROM_PACKAGE,
        NameSource::TitleResource => NAME_FROM_TITLE_RESOURCE,
        NameSource::FileName => NAME_FROM_FILE,
    });
    put_bytes(&mut out, format.as_bytes());
    put_bytes(&mut out, &metadata.icon);
    put_bytes(&mut out, metadata.note.as_deref().unwrap_or("").as_bytes());
    out
}

pub fn not_a_game() -> Vec<u8> {
    vec![STATUS_NOT_A_GAME]
}

pub fn error(message: &str) -> Vec<u8> {
    let mut out = vec![STATUS_ERROR];
    put_bytes(&mut out, message.as_bytes());
    out
}

/// A DLC package: the game it belongs to and its name
pub fn dlc(header: &XContentHeader) -> Vec<u8> {
    let mut out = vec![STATUS_DLC];
    out.extend_from_slice(&header.title_id.to_be_bytes());
    put_bytes(&mut out, header.display_name.as_bytes());
    out
}
