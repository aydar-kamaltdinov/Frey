// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Error type shared by every format reader.

use std::fmt;
use std::io;

#[derive(Debug)]
pub enum Error {
    /// The underlying storage failed (missing file, short read, revoked descriptor)
    Io(io::Error),
    /// The bytes do not form a valid instance of the format
    Malformed(String),
    /// A valid format variant that the reader does not handle yet
    Unsupported(String),
    /// A path that does not exist inside a volume
    NotFound(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn malformed(message: impl Into<String>) -> Self {
        Self::Malformed(message.into())
    }

    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::Unsupported(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "I/O error: {error}"),
            Self::Malformed(message) => write!(f, "malformed data: {message}"),
            Self::Unsupported(message) => write!(f, "unsupported: {message}"),
            Self::NotFound(path) => write!(f, "not found: {path}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}
