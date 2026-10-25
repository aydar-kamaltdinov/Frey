//! `frey-run`: run a game's main thread on the interpreter until it stops.
//!
//! ```text
//! frey-run <dump|file.xex> [max steps]
//! ```
//!
//! Prints why it stopped (the first unimplemented import with its arguments, a CPU exit, ...),
//! the instruction count and how often each import was called — the next step of the
//! bring-up loop.

use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use frey_cpu::isa::disasm;
use frey_cpu::memory::Memory;
use frey_formats::game;
use frey_formats::storage::{FileStorage, ReadAt};
use frey_formats::volume::Volume;
use frey_formats::xex::Xex;
use frey_formats::{Error, Result};
use frey_system::{Stop, System};

const DEFAULT_STEPS: u64 = 100_000_000;
const CONTEXT_WORDS: u32 = 4;
const FILE_LOG_SHOWN: usize = 20;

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

/// The executable and, for a game dump, its volume (mounted as the disc).
fn load(path: &Path) -> Result<(Xex, Option<Arc<dyn Volume>>)> {
    if let Ok(Some(dump)) = game::open(path) {
        let volume: Arc<dyn Volume> = Arc::from(dump.open_volume()?);
        let xex = Xex::read(volume.open(game::EXECUTABLE)?.as_ref())?;
        return Ok((xex, Some(volume)));
    }
    let storage: Arc<dyn ReadAt> = Arc::new(FileStorage::open(path)?);
    Ok((Xex::read(storage.as_ref())?, None))
}

/// Index of the thread with this id (ids start at 1 in creation order)
fn thread_index(system: &System, id: u32) -> usize {
    system
        .kernel
        .scheduler
        .threads
        .iter()
        .position(|thread| thread.block.id == id)
        .unwrap_or(0)
}

fn run(arguments: &[String]) -> Result<()> {
    let path = arguments
        .first()
        .ok_or_else(|| Error::malformed("usage: frey-run <dump|xex> [max steps]"))?;
    let steps = arguments
        .get(1)
        .and_then(|text| text.parse().ok())
        .unwrap_or(DEFAULT_STEPS);
    let (xex, disc) = load(Path::new(path))?;
    let mut system =
        System::load(&xex, disc).map_err(|error| Error::malformed(format!("load: {error:?}")))?;
    println!(
        "image {:08X}+{:#x}, entry {:08X}, {} import thunks, {} variables",
        system.image.base,
        system.image.size,
        system.image.entry_point,
        system.image.thunks.len(),
        system.image.variables.len()
    );
    let started = Instant::now();
    let stop = system.run(steps);
    let elapsed = started.elapsed();
    let retired = system.retired_instructions;
    println!(
        "ran {retired} instructions in {:.2} s ({:.1} M/s)",
        elapsed.as_secs_f64(),
        retired as f64 / elapsed.as_secs_f64().max(1e-9) / 1e6
    );
    let mut focus = 0usize;
    match &stop {
        Stop::UnimplementedImport {
            import,
            arguments,
            caller,
            thread,
        } => {
            println!(
                "stop: unimplemented import {} (thread {thread}, called from {caller:08X})",
                import.display_name()
            );
            println!(
                "  r3-r10: {}",
                arguments.map(|a| format!("{a:X}")).join(" ")
            );
            focus = thread_index(&system, *thread);
        }
        Stop::Cpu { thread, .. } | Stop::ImportFailed { thread, .. } => {
            println!("stop: {stop:?}");
            focus = thread_index(&system, *thread);
        }
        other => println!("stop: {other:?}"),
    }
    for thread in &system.kernel.scheduler.threads {
        println!(
            "thread {:>2}  pc {:08X}  lr {:08X}  suspend {}  {:?}",
            thread.block.id, thread.state.pc, thread.state.lr, thread.suspend_count, thread.status
        );
    }
    let state = &system.kernel.scheduler.threads[focus].state;
    let pc = state.pc;
    println!(
        "thread {} pc {pc:08X}  lr {:08X}  r1 {:08X}",
        focus + 1,
        state.lr,
        state.gpr[1]
    );
    let decoder = frey_cpu::isa::Decoder::new();
    for offset in 0..CONTEXT_WORDS {
        let address = pc.wrapping_add(4 * offset);
        if let Ok(word) = system.memory.read_u32(address) {
            let text = decoder
                .decode(word)
                .map(|instruction| disasm::format(&instruction, address))
                .unwrap_or_else(|| format!(".long {word:08X}"));
            println!("  {address:08X}  {text}");
        }
    }
    for line in &system.kernel.log {
        println!("kernel: {line}");
    }
    let log = &system.kernel.files.log;
    println!("file requests: {}", log.len());
    for line in log.iter().rev().take(FILE_LOG_SHOWN).rev() {
        println!("  {line}");
    }
    let mut calls: Vec<_> = system.import_calls.iter().collect();
    calls.sort_by_key(|(_, count)| std::cmp::Reverse(**count));
    println!("imports called: {}", calls.len());
    for (name, count) in calls.iter().take(20) {
        println!("  {count:>8}  {name}");
    }
    Ok(())
}
