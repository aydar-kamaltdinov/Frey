// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! `frey-inspect`: what is this dump, and what is inside it.
//!
//! ```text
//! frey-inspect <dump>                     format, title id, name, icon, executable summary
//! frey-inspect <dump> --files             every file of the game volume
//! frey-inspect <dump> --imports           import libraries with every ordinal
//! frey-inspect <dump> --image <out.bin>   write the decoded PE image of default.xex
//! frey-inspect <dump> --icon <out.png>    write the embedded icon
//! frey-inspect <dump> --extract <file> <out>  write one file of the game volume
//! frey-inspect --scan <directory>         every dump under a games directory
//! frey-inspect --xex <file.xex> [...]     a bare executable outside any dump
//! ```

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use frey_formats::game::{self, scan, GameDump};
use frey_formats::storage::{FileStorage, ReadAt};
use frey_formats::volume;
use frey_formats::xex::imports::{self, ImportKind};
use frey_formats::xex::Xex;
use frey_formats::Result;

struct Options {
    files: bool,
    imports: bool,
    image: Option<PathBuf>,
    icon: Option<PathBuf>,
    extract: Option<(String, PathBuf)>,
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn usage() -> frey_formats::Error {
    frey_formats::Error::malformed(
        "usage: frey-inspect <dump> [--files] [--imports] [--image out] [--icon out] [--extract file out] | --scan <dir> | --xex <file>",
    )
}

fn run(arguments: &[String]) -> Result<()> {
    let first = arguments.first().ok_or_else(usage)?;
    let mut options = Options {
        files: false,
        imports: false,
        image: None,
        icon: None,
        extract: None,
    };
    let mut rest = arguments[1..].iter();
    let mut target = None;
    while let Some(argument) = rest.next() {
        match argument.as_str() {
            "--files" => options.files = true,
            "--imports" => options.imports = true,
            "--image" => options.image = rest.next().map(PathBuf::from),
            "--icon" => options.icon = rest.next().map(PathBuf::from),
            "--extract" => {
                let file = rest.next().ok_or_else(usage)?.clone();
                options.extract = Some((file, PathBuf::from(rest.next().ok_or_else(usage)?)));
            }
            other if target.is_none() => target = Some(other.to_string()),
            _ => return Err(usage()),
        }
    }
    match first.as_str() {
        "--scan" => scan_directory(Path::new(target.as_deref().ok_or_else(usage)?)),
        "--xex" => {
            let path = target.ok_or_else(usage)?;
            let storage: Arc<dyn ReadAt> = Arc::new(FileStorage::open(Path::new(&path))?);
            executable(storage.as_ref(), &options)
        }
        path => {
            if target.is_some() {
                return Err(usage());
            }
            dump(Path::new(path), &options)
        }
    }
}

fn scan_directory(root: &Path) -> Result<()> {
    let result = scan::scan(root);
    for game in &result.games {
        match game.metadata() {
            Ok(metadata) => {
                let title = if metadata.disc_count > 1 {
                    format!(
                        "{} (disc {}/{})",
                        metadata.title, metadata.disc_number, metadata.disc_count
                    )
                } else {
                    metadata.title
                };
                println!(
                    "{:<5} {:08X}  {:<40}  icon {:>6} B  {}",
                    game.format.label(),
                    metadata.title_id,
                    title,
                    metadata.icon.len(),
                    game.path.display()
                );
            }
            Err(error) => println!(
                "{:<5} ?         {}  ({error})",
                game.format.label(),
                game.path.display()
            ),
        }
    }
    for (path, warning) in &result.warnings {
        println!("warning: {}: {warning}", path.display());
    }
    println!(
        "{} games, {} warnings",
        result.games.len(),
        result.warnings.len()
    );
    Ok(())
}

fn dump(path: &Path, options: &Options) -> Result<()> {
    let game: GameDump = game::open(path)?.ok_or_else(|| {
        frey_formats::Error::unsupported("not a game dump (update, DLC or other file)")
    })?;
    let metadata = game.metadata()?;
    println!("format     {}", game.format.label());
    println!("title id   {:08X}", metadata.title_id);
    println!("media id   {:08X}", metadata.media_id);
    println!("title      {} ({:?})", metadata.title, metadata.name_source);
    println!(
        "disc       {}/{}",
        metadata.disc_number, metadata.disc_count
    );
    println!("icon       {} bytes", metadata.icon.len());
    if let Some(note) = &metadata.note {
        println!("note       {note}");
    }
    if let Some(out) = &options.icon {
        std::fs::write(out, &metadata.icon)?;
    }
    let volume = game.open_volume()?;
    if options.files {
        for (file, size) in volume::walk_files(volume.as_ref())? {
            println!("  {size:>12}  {file}");
        }
    }
    if let Some((file, out)) = &options.extract {
        let storage = volume.open(file)?;
        std::fs::write(out, storage.read_vec(0, storage.len() as usize)?)?;
        println!("wrote      {file} to {}", out.display());
    }
    let executable_file = volume.open(game::EXECUTABLE)?;
    executable(executable_file.as_ref(), options)
}

fn executable(storage: &dyn ReadAt, options: &Options) -> Result<()> {
    let xex = Xex::read(storage)?;
    let format = xex.file_format()?;
    let security = xex.security_info()?;
    let base = xex.image_base()?;
    println!(
        "xex        {} bytes, encrypted {}, {:?}",
        storage.len(),
        format.encrypted,
        short(&format.compression)
    );
    println!(
        "image      base {base:08X}, size {:#x}, entry {:08X?}",
        security.image_size,
        xex.entry_point()
    );
    if let Some(name) = xex.original_name()? {
        println!("pe name    {name}");
    }
    if let Some(info) = xex.execution_info()? {
        println!(
            "execution  title {:08X} media {:08X} version {:08X}",
            info.title_id, info.media_id, info.version
        );
    }
    let image = xex.decode_image()?;
    println!(
        "decoded    {} bytes with the {} key",
        image.data.len(),
        image.key
    );
    for resource in xex.resources()? {
        println!(
            "resource   {:<8} {:08X} {:#x}",
            resource.name, resource.address, resource.size
        );
    }
    for library in xex.import_libraries()? {
        let records = imports::records(&library, &image.data, base)?;
        let thunks = records
            .iter()
            .filter(|record| record.kind == ImportKind::Thunk)
            .count();
        println!(
            "import     {:<14} v{:08X}  {} records ({} thunks)",
            library.name,
            library.version,
            records.len(),
            thunks
        );
        if options.imports {
            for record in records {
                println!(
                    "    {:08X}  {:?}  ordinal {:#05x}",
                    record.address, record.kind, record.ordinal
                );
            }
        }
    }
    if let Some(out) = &options.image {
        std::fs::write(out, &image.data)?;
        println!("wrote      {}", out.display());
    }
    Ok(())
}

fn short(compression: &frey_formats::xex::header::Compression) -> String {
    use frey_formats::xex::header::Compression::*;
    match compression {
        None => "uncompressed".into(),
        Basic(blocks) => format!("basic, {} blocks", blocks.len()),
        Normal { window_size, .. } => format!("LZX, window {window_size:#x}"),
        Delta { window_size, .. } => format!("delta patch, LZX window {window_size:#x}"),
    }
}
