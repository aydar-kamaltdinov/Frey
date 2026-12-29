// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Recognising game dumps and reading their library metadata.
//!
//! Formats seen on the device (Obsidian "Frey/04 Форматы игр"):
//! - extracted folder with `default.xex` (NFS Most Wanted);
//! - disc image `.iso` (Fable II);
//! - ZArchive `.zar` with a game tree;
//! - Games on Demand: `<TitleID>/00007000/<header>` + `<header>.data/DataNNNN` (Gears, Forza);
//! - STFS package: `<TitleID>/000D0000/<package>` (XBLA: Beyond Good & Evil HD).
//!
//! Metadata (decision F5): packages describe themselves in the XContent header; folders and
//! discs are described by the executable's execution info and XDBF resource. Covers from the
//! network are the app's business, keyed by the title id read here.
//!
//! The metadata readers take a `ReadAt`, so the Android app can call them on SAF descriptors;
//! [`scan`] and [`open`] work on host paths (desktop, CLI).

pub mod scan;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::storage::{FileStorage, ReadAt};
use crate::volume::folder::FolderVolume;
use crate::volume::gdfx::GdfxVolume;
use crate::volume::stfs::StfsVolume;
use crate::volume::zarchive::ZArchiveVolume;
use crate::volume::{svod, Volume};
use crate::xcontent::{ContentKind, VolumeDescriptor, XContentHeader};
use crate::xdbf::Xdbf;
use crate::xex::{resources, Xex};

/// The executable every dump format names the same way.
pub const EXECUTABLE: &str = "default.xex";
pub const DISC_IMAGE_EXTENSION: &str = "iso";
pub const ZARCHIVE_EXTENSION: &str = "zar";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DumpFormat {
    Folder,
    DiscImage,
    ZArchive,
    GamesOnDemand,
    /// STFS package: XBLA, demo or installed game
    Package(ContentKind),
}

impl DumpFormat {
    /// Short label for the library card.
    pub fn label(self) -> &'static str {
        match self {
            Self::Folder => "FOLDER",
            Self::DiscImage => "ISO",
            Self::ZArchive => "ZAR",
            Self::GamesOnDemand => "GOD",
            Self::Package(ContentKind::ArcadeTitle) => "XBLA",
            Self::Package(ContentKind::GameDemo) => "DEMO",
            Self::Package(_) => "STFS",
        }
    }
}

/// Where the library name came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NameSource {
    PackageHeader,
    TitleResource,
    FileName,
}

#[derive(Clone, Debug)]
pub struct GameMetadata {
    pub title_id: u32,
    pub media_id: u32,
    pub disc_number: u8,
    pub disc_count: u8,
    pub title: String,
    pub name_source: NameSource,
    /// Embedded PNG (title thumbnail or XDBF title image); empty when absent
    pub icon: Vec<u8>,
    /// Why some metadata is missing, for the card's details
    pub note: Option<String>,
}

/// A recognised dump on the host file system.
#[derive(Clone, Debug)]
pub struct GameDump {
    pub format: DumpFormat,
    /// Folder directory, disc image file, or package header file
    pub path: PathBuf,
}

impl GameDump {
    /// Name of the dump on disk, used when the metadata has none.
    pub fn file_name(&self) -> String {
        let stem = match self.format {
            DumpFormat::DiscImage | DumpFormat::ZArchive => self.path.file_stem(),
            _ => self.path.file_name(),
        };
        stem.map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    pub fn open_volume(&self) -> Result<Box<dyn Volume>> {
        match self.format {
            DumpFormat::Folder => Ok(Box::new(FolderVolume::host(&self.path))),
            DumpFormat::ZArchive => {
                let storage = Arc::new(FileStorage::open(&self.path)?);
                Ok(Box::new(ZArchiveVolume::open(storage)?))
            }
            DumpFormat::DiscImage => {
                let storage: Arc<dyn ReadAt> = Arc::new(FileStorage::open(&self.path)?);
                Ok(Box::new(GdfxVolume::open(storage)?))
            }
            DumpFormat::GamesOnDemand | DumpFormat::Package(_) => {
                let storage: Arc<dyn ReadAt> = Arc::new(FileStorage::open(&self.path)?);
                let header = XContentHeader::read(storage.as_ref())?;
                open_package(&self.path, storage, &header)
            }
        }
    }

    /// The languages of the game (`languages`), read from its executable
    pub fn languages(&self) -> Result<Vec<(u32, String)>> {
        languages(self.open_volume()?.open(EXECUTABLE)?.as_ref())
    }

    pub fn metadata(&self) -> Result<GameMetadata> {
        let mut metadata = match self.format {
            DumpFormat::GamesOnDemand | DumpFormat::Package(_) => {
                package_metadata(&FileStorage::open(&self.path)?)?
            }
            DumpFormat::Folder | DumpFormat::DiscImage | DumpFormat::ZArchive => {
                executable_metadata(self.open_volume()?.open(EXECUTABLE)?.as_ref())?
            }
        };
        if metadata.title.trim().is_empty() {
            metadata.title = self.file_name();
            metadata.name_source = NameSource::FileName;
        }
        Ok(metadata)
    }
}

/// Opens the file system of a package whose header file is at `path`.
pub fn open_package(
    path: &Path,
    storage: Arc<dyn ReadAt>,
    header: &XContentHeader,
) -> Result<Box<dyn Volume>> {
    match header.descriptor {
        VolumeDescriptor::Stfs(descriptor) => Ok(Box::new(StfsVolume::open(
            storage,
            header.header_size,
            descriptor,
        )?)),
        VolumeDescriptor::Svod { flags, data_blocks } => {
            let mut directory = path.as_os_str().to_owned();
            directory.push(svod::constants::DATA_DIRECTORY_SUFFIX);
            let directory = PathBuf::from(directory);
            let files = (0..header.data_file_count)
                .map(|index| {
                    let file = directory.join(svod::data_file_name(index));
                    FileStorage::open(&file)
                        .map(|storage| Arc::new(storage) as Arc<dyn ReadAt>)
                        .map_err(|_| Error::NotFound(file.display().to_string()))
                })
                .collect::<Result<_>>()?;
            Ok(Box::new(svod::open(files, data_blocks as u64, flags)?))
        }
    }
}

/// Library metadata from a package header (GOD, XBLA).
pub fn package_metadata(header_file: &dyn ReadAt) -> Result<GameMetadata> {
    let header = XContentHeader::read(header_file)?;
    let icon = if header.title_thumbnail.is_empty() {
        header.thumbnail.clone()
    } else {
        header.title_thumbnail.clone()
    };
    Ok(GameMetadata {
        title_id: header.title_id,
        media_id: header.media_id,
        disc_number: header.disc_number,
        disc_count: header.discs_in_set,
        title: header.name().to_string(),
        name_source: NameSource::PackageHeader,
        icon,
        note: None,
    })
}

/// Library metadata from an executable (folder, disc): execution info + XDBF resource.
///
/// The executable is decoded to reach its resources; a failure there keeps the title id and
/// records the reason in `note` instead of failing the whole entry.
pub fn executable_metadata(executable: &dyn ReadAt) -> Result<GameMetadata> {
    let xex = Xex::read(executable)?;
    let info = xex.execution_info()?.unwrap_or_default();
    let mut metadata = GameMetadata {
        title_id: info.title_id,
        media_id: info.media_id,
        disc_number: info.disc_number,
        disc_count: info.disc_count,
        title: String::new(),
        name_source: NameSource::TitleResource,
        icon: Vec::new(),
        note: None,
    };
    match title_resource(&xex, info.title_id) {
        Ok((title, icon)) => {
            metadata.title = title;
            metadata.icon = icon;
        }
        Err(error) => metadata.note = Some(error.to_string()),
    }
    Ok(metadata)
}

/// The languages a game's title resource has string tables for, each with the title's name
/// in it (empty when the table has none): (XC_LANGUAGE id, name), in id order
pub fn languages(executable: &dyn ReadAt) -> Result<Vec<(u32, String)>> {
    let xex = Xex::read(executable)?;
    let title_id = xex.execution_info()?.unwrap_or_default().title_id;
    let wanted = format!("{title_id:08X}");
    let resource = xex
        .resources()?
        .into_iter()
        .find(|resource| resource.name.eq_ignore_ascii_case(&wanted))
        .ok_or_else(|| Error::NotFound(format!("title resource {wanted}")))?;
    let image = xex.decode_image()?;
    let data = resources::bytes(&resource, &image.data, xex.image_base()?)?;
    let xdbf = Xdbf::parse(data)?;
    xdbf.languages()
        .into_iter()
        .map(|language| Ok((language, xdbf.title_name_in(language)?.unwrap_or_default())))
        .collect()
}

fn title_resource(xex: &Xex, title_id: u32) -> Result<(String, Vec<u8>)> {
    let wanted = format!("{title_id:08X}");
    let resource = xex
        .resources()?
        .into_iter()
        .find(|resource| resource.name.eq_ignore_ascii_case(&wanted))
        .ok_or_else(|| Error::NotFound(format!("title resource {wanted}")))?;
    let image = xex.decode_image()?;
    let data = resources::bytes(&resource, &image.data, xex.image_base()?)?;
    let xdbf = Xdbf::parse(data)?;
    let title = xdbf.title_name()?.unwrap_or_default();
    let icon = xdbf.title_image()?.map(<[u8]>::to_vec).unwrap_or_default();
    Ok((title, icon))
}

/// Recognises the dump at `path`, or `None` when it is not a game (updates, DLC, other files).
pub fn open(path: &Path) -> Result<Option<GameDump>> {
    if path.is_dir() {
        let executable = FolderVolume::host(path).entry(EXECUTABLE)?;
        return Ok(executable
            .filter(|entry| !entry.is_directory())
            .map(|_| GameDump {
                format: DumpFormat::Folder,
                path: path.to_path_buf(),
            }));
    }
    for (extension, format) in [
        (DISC_IMAGE_EXTENSION, DumpFormat::DiscImage),
        (ZARCHIVE_EXTENSION, DumpFormat::ZArchive),
    ] {
        if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(extension))
        {
            return Ok(Some(GameDump {
                format,
                path: path.to_path_buf(),
            }));
        }
    }
    let storage = FileStorage::open(path)?;
    if storage.len() < 4 || crate::xcontent::signature(&storage.read_vec(0, 4)?).is_none() {
        return Ok(None);
    }
    let header = XContentHeader::read(&storage)?;
    if !header.kind.is_game() {
        return Ok(None);
    }
    let format = match header.descriptor {
        VolumeDescriptor::Svod { .. } => DumpFormat::GamesOnDemand,
        VolumeDescriptor::Stfs(_) => DumpFormat::Package(header.kind),
    };
    Ok(Some(GameDump {
        format,
        path: path.to_path_buf(),
    }))
}

#[cfg(test)]
mod tests {
    /// A real dump (env FREY_TEST_GAME=<path>): its languages with the title in each, to see
    /// which XC_LANGUAGE id holds which language
    #[test]
    #[ignore = "needs a game dump on the host"]
    fn real_game_languages() {
        let path = std::env::var("FREY_TEST_GAME").expect("FREY_TEST_GAME=<dump path>");
        let dump = super::open(std::path::Path::new(&path)).unwrap().unwrap();
        let languages = dump.languages().unwrap();
        for (language, name) in &languages {
            eprintln!("language {language}: {name}");
        }
        assert!(!languages.is_empty());
    }
}
