// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The workers' journal (`parallel`): each worker keeps a ring of its last events (threads
//! picked and given back, kernel calls with their first arguments), no lock taken. When a run
//! stops on a fault the rings are merged by time and printed with the threads' state and the
//! faulting thread's registers and the memory they point at: what ran at once with what, and
//! on which objects, from the first crash.
//! Successful inline calls that simply continue execution are counted in
//! FastCalls. Include their arguments and timestamps in detailed traces only.

use frey_cpu::memory::Memory;

use super::{Stop, System};
use crate::kernel::layout::pcr;

/// Events each worker keeps, and printed after a fault (the latest, all workers); env
/// `FREY_JOURNAL_EVENTS` sets both, for traces that need a longer history
const RING_EVENTS: usize = 2048;
const PRINTED_EVENTS: usize = 1500;

fn ring_events() -> usize {
    static EVENTS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *EVENTS.get_or_init(|| {
        std::env::var("FREY_JOURNAL_EVENTS")
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(RING_EVENTS)
    })
}

fn printed_events() -> usize {
    match std::env::var("FREY_JOURNAL_EVENTS") {
        Ok(_) => usize::MAX,
        Err(_) => PRINTED_EVENTS,
    }
}
/// Registers whose pointed-at memory is printed after a fault, each address once: all but the
/// stack pointer and the fixed ones. The slot a wrong function pointer came from was in r11
/// alone (Shadow of Mordor's command ring) while only six registers were printed
const POINTER_REGISTERS: std::ops::RangeInclusive<usize> = 3..=31;
/// Bytes printed at each such pointer
const POINTED_BYTES: u32 = 64;

#[derive(Clone, Copy)]
pub(super) enum Event {
    /// Thread (scheduler index) picked
    Pick { thread: usize },
    /// Thread given back at `pc` after `steps`
    GiveBack { thread: usize, pc: u32, steps: u64 },
    /// Kernel call at `site` with r3-r5 (`fast`: without the kernel's lock)
    Call {
        thread: usize,
        site: u32,
        arguments: [u32; 3],
        fast: bool,
    },
    /// A traced instruction ran (`FREY_TRACE_PC`)
    Trace {
        thread: usize,
        record: frey_cpu::jit::trace::Record,
    },
    /// A store into the watched range (`FREY_WATCH_RANGE`)
    Write {
        thread: usize,
        write: crate::memory::watched::Write,
    },
}

#[derive(Clone, Copy)]
struct Entry {
    nanos: u64,
    worker: usize,
    event: Event,
}

/// One worker's ring
pub(super) struct Ring {
    worker: usize,
    detailed: bool,
    capacity: usize,
    entries: Vec<Entry>,
    next: usize,
}

impl Ring {
    pub(super) fn new(worker: usize) -> Self {
        let capacity = ring_events();
        Self {
            worker,
            detailed: capacity != 0
                && [
                    "FREY_JOURNAL_EVENTS",
                    "FREY_TRACE_PC",
                    "FREY_WATCH",
                    "FREY_WATCH_VALUE",
                    "FREY_WATCH_RANGE",
                    "FREY_WATCH_OBJECT",
                ]
                .into_iter()
                .any(|name| std::env::var_os(name).is_some()),
            capacity,
            entries: Vec::with_capacity(capacity),
            next: 0,
        }
    }

    #[inline]
    pub(super) fn detailed(&self) -> bool {
        self.detailed
    }

    pub(super) fn record(&mut self, event: Event) {
        if self.capacity != 0 {
            self.record_at(frey_cpu::jit::trace::now_nanos(), event);
        }
    }

    /// An event with the time it happened (`frey_cpu::jit::trace::now_nanos`)
    pub(super) fn record_at(&mut self, nanos: u64, event: Event) {
        if self.capacity == 0 {
            return;
        }
        let entry = Entry {
            nanos,
            worker: self.worker,
            event,
        };
        if self.entries.len() < self.capacity {
            self.entries.push(entry);
        } else {
            self.entries[self.next] = entry;
        }
        self.next += 1;
        if self.next == self.capacity {
            self.next = 0;
        }
    }
}

impl System {
    /// After a stop on a fault: the merged journal, the threads and the faulting thread's
    /// registers and pointed-at memory (stderr)
    pub(super) fn print_journal<'a>(&mut self, rings: impl Iterator<Item = &'a Ring>, stop: &Stop) {
        let Stop::Cpu {
            exit: frey_cpu::interpreter::Exit::MemoryFault(fault),
            pc,
            thread,
        } = stop
        else {
            return;
        };
        let mut entries: Vec<Entry> = rings
            .flat_map(|ring| ring.entries.iter().copied())
            .collect();
        entries.sort_by_key(|entry| entry.nanos);
        let first = entries.len().saturating_sub(printed_events());
        eprintln!(
            "journal: fault at {:08X} (write {}) pc {pc:08X} thread {thread}; last {} events:",
            fault.address,
            fault.write,
            entries.len() - first
        );
        for entry in &entries[first..] {
            eprintln!(
                "  {:>12} ns  worker {}  {}",
                entry.nanos,
                entry.worker,
                self.describe(&entry.event)
            );
        }
        self.print_threads();
        self.print_fault_thread(*thread);
    }

    fn thread_id(&self, index: usize) -> u32 {
        self.kernel
            .scheduler
            .threads
            .get(index)
            .map_or(0, |thread| thread.block.id)
    }

    fn describe(&self, event: &Event) -> String {
        match *event {
            Event::Pick { thread } => format!("picks thread {}", self.thread_id(thread)),
            Event::GiveBack { thread, pc, steps } => {
                format!(
                    "gives back thread {} at {pc:08X} after {steps}",
                    self.thread_id(thread)
                )
            }
            Event::Call {
                thread,
                site,
                arguments: [a, b, c],
                fast,
            } => {
                let name = self
                    .import_by_site
                    .get(&site)
                    .and_then(|&slot| self.imports[slot].import.name)
                    .unwrap_or("internal");
                let lock = if fast { " (no lock)" } else { "" };
                format!(
                    "thread {} calls {name}{lock}  r3 {a:08X} r4 {b:08X} r5 {c:08X}",
                    self.thread_id(thread)
                )
            }
            Event::Trace { thread, record } => {
                let registers: Vec<String> = frey_cpu::jit::trace::REGISTERS
                    .iter()
                    .zip(record.registers)
                    .map(|(register, value)| format!("r{register} {value:08X}"))
                    .collect();
                format!(
                    "thread {} at {:08X}  {}",
                    self.thread_id(thread),
                    record.pc,
                    registers.join(" ")
                )
            }
            Event::Write { thread, write } => format!(
                "thread {} writes {:08X} = {:0width$X} ({} bytes)",
                self.thread_id(thread),
                write.address,
                write.value,
                write.bytes,
                width = 2 * write.bytes as usize
            ),
        }
    }

    fn print_threads(&mut self) {
        eprintln!("journal: threads (id, processor, IRQL, status, pc, lr):");
        for index in 0..self.kernel.scheduler.threads.len() {
            let thread = &self.kernel.scheduler.threads[index];
            let (id, processor, status) = (
                thread.block.id,
                thread.processor(),
                format!("{:?}", thread.status),
            );
            let (pc, lr, pcr_address) = (
                thread.state.pc,
                thread.state.lr as u32,
                thread.state.gpr[13] as u32,
            );
            let irql = self
                .memory
                .read_u8(pcr_address + pcr::CURRENT_IRQL)
                .unwrap_or(0xFF);
            eprintln!("  thread {id:>2}  processor {processor}  IRQL {irql}  {status}  pc {pc:08X}  lr {lr:08X}");
        }
    }

    fn print_fault_thread(&mut self, id: u32) {
        let Some(index) = self
            .kernel
            .scheduler
            .threads
            .iter()
            .position(|thread| thread.block.id == id)
        else {
            return;
        };
        let gpr = self.kernel.scheduler.threads[index].state.gpr;
        let registers: Vec<String> = (0..32)
            .map(|n| format!("r{n}={:08X}", gpr[n] as u32))
            .collect();
        eprintln!("journal: thread {id} registers: {}", registers.join(" "));
        let mut printed = Vec::new();
        for register in POINTER_REGISTERS {
            let address = gpr[register] as u32;
            if printed.contains(&address) || self.memory.read_u32(address).is_err() {
                continue;
            }
            printed.push(address);
            let words: Vec<String> = (0..POINTED_BYTES / 4)
                .map(|word| {
                    self.memory
                        .read_u32(address.wrapping_add(4 * word))
                        .map_or("--------".into(), |value| format!("{value:08X}"))
                })
                .collect();
            eprintln!("journal: [r{register} {address:08X}] {}", words.join(" "));
        }
        self.print_last_writers(&gpr);
    }

    /// Who last wrote the memory each register points at, where it falls in the watched range
    /// (`FREY_WATCH_RANGE`): the store that broke a structure, with its thread, from the first
    /// fault (a heap's range catches what overwrote a node or a free list)
    fn print_last_writers(&mut self, gpr: &[u64; 32]) {
        use crate::memory::watched;
        let Some((start, end)) = watched::range() else {
            return;
        };
        let elapsed = frey_cpu::jit::trace::now_nanos();
        for (register, value) in gpr.iter().enumerate() {
            let address = (*value as u32) & !7;
            if address < start || address >= end {
                continue;
            }
            let writes: Vec<String> = (0..POINTED_BYTES / 8)
                .map(|granule| {
                    let at = address.wrapping_add(8 * granule);
                    let words = (0..2)
                        .map(|word| {
                            self.memory
                                .read_u32(at + 4 * word)
                                .map_or("--------".into(), |value| format!("{value:08X}"))
                        })
                        .collect::<Vec<_>>()
                        .join(" ");
                    match watched::last_write(at) {
                        Some((pc, kthread, nanos)) => format!(
                            "{at:08X} {words} by pc {pc:08X} thread {} {:.3} ms ago",
                            self.thread_of_kthread(kthread),
                            elapsed.saturating_sub(nanos) as f64 / 1e6
                        ),
                        None => format!("{at:08X} {words} not written since the watch began"),
                    }
                })
                .collect();
            eprintln!("journal: last writes at r{register}: {}", writes.join("; "));
        }
    }

    /// A KTHREAD as the journal names threads (its id), or the KTHREAD itself when unknown
    fn thread_of_kthread(&self, kthread: u32) -> String {
        self.kernel
            .scheduler
            .threads
            .iter()
            .find(|thread| thread.block.kthread == kthread)
            .map_or(format!("KTHREAD {kthread:08X}"), |thread| {
                thread.block.id.to_string()
            })
    }
}
