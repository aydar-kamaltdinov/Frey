// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! `frey-disasm`: instructions of a game's executable.
//!
//! ```text
//! frey-disasm <dump|file.xex> --coverage [--out report.tsv]   instruction use in code sections
//! frey-disasm <dump|file.xex> --at <hex address> [--count N]   listing
//! ```
//!
//! `--update <package or its directory>` lists the executable as that title update makes it.
//!
//! ```text
//! ```
//!
//! The coverage report answers "which table rows does this game use, and which code words does
//! the table not decode" — the to-do list for the interpreter. Every word of a code section is
//! counted, so data embedded in code (jump tables, constants) shows up as undecoded words too.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use frey_cpu::interpreter::Interpreter;
use frey_cpu::isa::{disasm, Decoder, Source};
use frey_formats::game;
use frey_formats::pe;
use frey_formats::storage::{FileStorage, ReadAt};
use frey_formats::xex::Xex;
use frey_formats::{Error, Result};

const WORD: usize = 4;
const DEFAULT_LISTING: usize = 32;
const UNDECODED_SHOWN: usize = 20;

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

fn usage() -> Error {
    Error::malformed(
        "usage: frey-disasm <dump|xex> [--update <package>] (--coverage [--out file] | --at <hex> [--count N])",
    )
}

fn load(path: &Path) -> Result<Xex> {
    if let Ok(Some(dump)) = game::open(path) {
        let volume = dump.open_volume()?;
        return Xex::read(volume.open(game::EXECUTABLE)?.as_ref());
    }
    let storage: Arc<dyn ReadAt> = Arc::new(FileStorage::open(path)?);
    Xex::read(storage.as_ref())
}

fn run(arguments: &[String]) -> Result<()> {
    let path = arguments.first().ok_or_else(usage)?;
    let mut xex = load(Path::new(path))?;
    let mut rest = arguments[1..].iter();
    let mut out = None;
    let mut at = None;
    let mut count = DEFAULT_LISTING;
    let mut coverage = false;
    while let Some(argument) = rest.next() {
        match argument.as_str() {
            "--coverage" => coverage = true,
            "--out" => out = rest.next().cloned(),
            "--update" => {
                let package = rest.next().ok_or_else(usage)?;
                let (update, log) =
                    frey_system::kernel::title_update::apply(&[package.into()], &xex);
                log.iter().for_each(|line| eprintln!("{line}"));
                xex = update
                    .and_then(|update| update.executable)
                    .ok_or_else(|| Error::malformed("no title update with an executable patch"))?;
            }
            "--at" => {
                at = rest
                    .next()
                    .and_then(|text| u32::from_str_radix(text.trim_start_matches("0x"), 16).ok())
            }
            "--count" => {
                count = rest
                    .next()
                    .and_then(|text| text.parse().ok())
                    .unwrap_or(count)
            }
            _ => return Err(usage()),
        }
    }
    let image = xex.decode_image()?.data;
    let base = xex.image_base()?;
    let interpreter = Interpreter::<frey_cpu::memory::FlatMemory>::new();
    let decoder = interpreter.decoder();
    if let Some(address) = at {
        return listing(decoder, &image, base, address, count);
    }
    if coverage {
        return report(&interpreter, &image, base, out.as_deref());
    }
    Err(usage())
}

fn word_at(image: &[u8], offset: usize) -> Option<u32> {
    image
        .get(offset..offset + WORD)
        .map(|bytes| u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn listing(decoder: &Decoder, image: &[u8], base: u32, address: u32, count: usize) -> Result<()> {
    let start = address
        .checked_sub(base)
        .ok_or_else(|| Error::malformed("address below the image"))? as usize;
    for index in 0..count {
        let offset = start + index * WORD;
        let Some(word) = word_at(image, offset) else {
            break;
        };
        let pc = base + offset as u32;
        let text = match decoder.decode(word) {
            Some(instruction) => disasm::format(&instruction, pc),
            None => format!(".long 0x{word:08X}"),
        };
        println!("{pc:08X}  {word:08X}  {text}");
    }
    Ok(())
}

fn report(
    interpreter: &Interpreter<frey_cpu::memory::FlatMemory>,
    image: &[u8],
    base: u32,
    out: Option<&str>,
) -> Result<()> {
    let decoder = interpreter.decoder();
    let sections = pe::sections(image)?;
    let mut used: BTreeMap<&'static str, (u64, Source)> = BTreeMap::new();
    let mut missing: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut undecoded: BTreeMap<u32, (u64, u32)> = BTreeMap::new();
    let (mut words, mut zero) = (0u64, 0u64);
    for section in sections.iter().filter(|section| section.is_code()) {
        let start = section.virtual_address as usize;
        let end = (start + section.virtual_size as usize).min(image.len());
        println!(
            "section {:<8} {:08X}..{:08X} code",
            section.name,
            base + start as u32,
            base + end as u32
        );
        for offset in (start..end).step_by(WORD) {
            let Some(word) = word_at(image, offset) else {
                break;
            };
            words += 1;
            if word == 0 {
                zero += 1;
                continue;
            }
            match decoder.decode(word) {
                Some(instruction) => {
                    let entry = used
                        .entry(instruction.opcode.mnemonic)
                        .or_insert((0, instruction.opcode.source));
                    entry.0 += 1;
                    if !interpreter.is_implemented(instruction.index) {
                        *missing.entry(instruction.opcode.mnemonic).or_default() += 1;
                    }
                }
                None => {
                    // Group unknown words by primary opcode and extended field to spot families
                    let key = word & 0xFC00_07FF;
                    let entry = undecoded.entry(key).or_insert((0, base + offset as u32));
                    entry.0 += 1;
                }
            }
        }
    }
    let decoded: u64 = used.values().map(|(count, _)| count).sum();
    let unknown: u64 = undecoded.values().map(|(count, _)| count).sum();
    let table_rows = frey_cpu::isa::table::all().count();
    println!(
        "words {words}: decoded {decoded} ({:.3}%), zero {zero}, undecoded {unknown} in {} patterns",
        100.0 * decoded as f64 / (words - zero).max(1) as f64,
        undecoded.len()
    );
    println!("table rows used: {} of {table_rows}", used.len());
    let mut by_source: BTreeMap<Source, u64> = BTreeMap::new();
    for (count, source) in used.values() {
        *by_source.entry(*source).or_default() += count;
    }
    for (source, count) in by_source {
        println!("  {source:?}: {count} words");
    }
    let mut missing: Vec<_> = missing.into_iter().collect();
    missing.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
    println!("used but not implemented: {} rows", missing.len());
    for (mnemonic, count) in &missing {
        println!("  {mnemonic:<14} x{count}");
    }
    let mut patterns: Vec<_> = undecoded.iter().collect();
    patterns.sort_by_key(|(_, (count, _))| std::cmp::Reverse(*count));
    for (key, (count, first)) in patterns.iter().take(UNDECODED_SHOWN) {
        println!(
            "  undecoded primary {:2} ext {:4}  x{count:<6} first at {first:08X}",
            **key >> 26,
            (**key & 0x7FF) >> 1
        );
    }
    if let Some(out) = out {
        let mut text = String::from("mnemonic\tcount\tsource\n");
        let mut rows: Vec<_> = used.iter().collect();
        rows.sort_by_key(|(_, (count, _))| std::cmp::Reverse(*count));
        for (mnemonic, (count, source)) in rows {
            text.push_str(&format!("{mnemonic}\t{count}\t{source:?}\n"));
        }
        std::fs::write(out, text)?;
        println!("wrote {out}");
    }
    Ok(())
}
