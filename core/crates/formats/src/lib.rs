// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Xbox 360 game dump formats for the Frey core.
//!
//! Layers, from the bottom up:
//! - [`storage`]: random-access byte sources (`ReadAt`): host files, Android descriptors,
//!   in-memory buffers, sub-ranges.
//! - [`volume`]: one file-tree interface over every dump format: extracted folder, disc image
//!   (GDFX), ZArchive, Games on Demand (SVOD) and STFS packages (XBLA, updates, DLC).
//! - [`xcontent`]: the CON/LIVE/PIRS package header (content type, title id, names, thumbnails).
//! - [`xex`]: the XEX2 executable: headers, decryption, decompression, imports, resources.
//! - [`xdbf`]: the title resource database (SPA): title name and icon.
//! - [`game`]: recognising a dump on disk and reading its library metadata.
//!
//! Everything is written from public format descriptions (Free60 and our own measurements on
//! dumps, see Obsidian "Frey/04 Форматы игр"); no emulator code is used as a reference.
//! Every parser is bounded: corrupted or truncated input returns an error, never panics.

pub mod bytes;
pub mod error;
pub mod game;
pub mod path;
pub mod pe;
pub mod png;
pub mod storage;
pub mod volume;
pub mod xcontent;
pub mod xdbf;
pub mod xex;

pub use error::{Error, Result};
