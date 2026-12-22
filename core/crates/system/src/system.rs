// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! One running title: memory, kernel state and the guest threads, run by the scheduler.

use std::time::Duration;

use frey_cpu::interpreter::{Exit, Interpreter};
use frey_cpu::jit::Jit;
use frey_cpu::memory::Memory;
use frey_cpu::state::ThreadState;
use frey_formats::xex::Xex;

use crate::hle::xboxkrnl::critical_section_routines::Routines as SectionRoutines;
use crate::hle::{self, Call, Failure, Outcome};
use crate::kernel::objects::{self, ObjectType};
use crate::kernel::scheduler::{GuestThread, ThreadStatus};
use crate::kernel::thread_block::ThreadBlock;
use crate::kernel::{graphics, Kernel};
use crate::loader::{self, Import, LoadError, LoadedImage, BLR, SC};
use crate::memory::GuestMemory;
use crate::system_data::SystemData;

pub mod display_sync;
pub(crate) mod fast_calls;
mod import_trace;
mod journal;
pub mod parallel;
pub(crate) mod poll;
pub(crate) mod spin_trace;
mod wake;
mod worker_pool;

/// A hold of the workers' lock longer than this is listed in the report (nanoseconds)
pub const LONG_HOLD_NANOS: u64 = 1_000_000;
/// Long holds listed at most (the latest)
pub const LONG_HOLDS_KEPT: usize = 40;

/// Instructions a thread runs before the scheduler moves on
const QUANTUM: u64 = 10_000;

/// The single-threaded quantum: `QUANTUM`, or for debugging env `FREY_QUANTUM=<n>` (small
/// quanta interleave threads almost anywhere, as hardware threads running at once do)
fn quantum() -> u64 {
    static VALUE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("FREY_QUANTUM")
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(QUANTUM)
    })
}
/// `twi 31,r0,20`: the debug-print service trap
const DEBUG_PRINT_TRAP: u32 = 0x0FE0_0014;
/// Debug prints noted, then dropped
const DEBUG_PRINTS_NOTED: usize = 64;

/// Instructions of the quantum a thread-priority hint (`or r31,r31,r31`) uses up
use frey_cpu::state::YIELD_HINT_COST;
/// Bytes kept free above the initial stack pointer (back chain and LR save area of the ABI)
pub const STACK_RESERVE: u32 = 0x100;
/// VSCR non-Java mode: Xenon vector code runs with denormals flushed
pub const VSCR_NON_JAVA: u32 = 1 << 16;
/// Turns between wait checks when nothing announced a change (a backstop)
const WAKE_CHECK_TURNS: u64 = 64;
/// A turn that ends in a yield after at most this many instructions did no work (a
/// `Sleep(0)` / spin-hint loop)
const IDLE_TURN_INSTRUCTIONS: u64 = 256;
/// The longest host sleep for a thread spinning on Sleep(0) alone
const IDLE_WAIT_LIMIT: Duration = Duration::from_millis(1);
/// How long a spinning thread is passed over while others can run (FILETIME ticks: 200 µs)
const SPIN_BACKOFF_TICKS: u64 = 200 * TICKS_PER_MICROSECOND;
/// FILETIME ticks per microsecond
const TICKS_PER_MICROSECOND: u64 = 10;

/// Only a runnable turn can be a spin. A parked thread already has a wake condition.
/// Check this before restoring a wait satisfied while the worker still had the registers.
fn spinning_after_turn(
    thread: &mut GuestThread,
    memory: &GuestMemory,
    steps: u64,
    budget: u64,
    idle_yield: bool,
    hint_spin: bool,
) -> bool {
    if !matches!(thread.status, ThreadStatus::Ready) {
        thread.quantum_end_count = 0;
        return false;
    }
    // Record full turns even on a yield so the history still tracks progress.
    let polling = steps >= budget && {
        let pc = thread.state.pc;
        let stores = crate::kernel::spin_loops::loop_stores(memory, pc);
        thread.note_worker_end(pc, stores, hint_spin)
    };
    idle_yield || polling
}

/// Why `run` returned.
#[derive(Debug)]
pub enum Stop {
    /// The step budget ran out
    StepLimit,
    /// A thread stopped on something the system does not handle
    Cpu { exit: Exit, pc: u32, thread: u32 },
    /// The title called an import with no implementation
    UnimplementedImport {
        import: Import,
        arguments: [u64; 8],
        caller: u32,
        thread: u32,
    },
    /// An implemented import could not handle its arguments
    ImportFailed {
        import: Import,
        reason: String,
        thread: u32,
    },
    /// The title stopped itself (bug check, back to the dashboard, another executable)
    TitleStopped {
        import: Import,
        reason: String,
        caller: u32,
        thread: u32,
    },
    /// The main thread returned or exited
    Exited(u32),
    /// Every thread waits and nothing can wake them
    Deadlock,
}

/// An executable a title asked to start in its place (`System::take_launch`): read from the
/// title's own files, with the disc to mount and the launch data the title set
pub struct Launch {
    pub xex: Xex,
    /// The path the title gave (XamLoaderLaunchTitle)
    pub path: String,
    pub disc: Option<std::sync::Arc<dyn frey_formats::volume::Volume>>,
    pub launch_data: Option<Vec<u8>>,
    /// The packages the title made (they stay on the console's hard drive)
    pub packages: crate::kernel::content::KeptPackages,
}

/// One imported function, resolved at load.
pub struct ImportSlot {
    pub import: Import,
    pub function: Option<hle::Function>,
    pub calls: u64,
}

/// What happened to the running thread after an import call.
enum AfterCall {
    Continue,
    EndQuantum,
    Stop(Stop),
}

pub struct System {
    pub memory: GuestMemory,
    /// The guest critical-section routines module thunks are routed to too
    section_routines: SectionRoutines,
    /// Enhancements applied to the game (`enhancements`), for their report lines
    pub enhancements: Vec<crate::enhancements::Applied>,
    pub data: SystemData,
    pub image: LoadedImage,
    pub kernel: Kernel,
    /// The CPU: the JIT, or the interpreter where it is unavailable (`FREY_INTERPRETER=1`)
    cpu: Jit<GuestMemory>,
    /// How many times each import was called
    /// Every imported function, resolved once at load: (import, implementation, calls)
    pub imports: Vec<ImportSlot>,
    /// Thunk address → index in `imports` (the per-call lookup)
    import_by_site: crate::address_map::AddressMap<usize>,
    pub retired_instructions: u64,
    /// Samples of (thread id, pc at the end of a quantum), counted: a cheap profile
    /// Whether `samples` started over (`FREY_HOT_FROM`)
    samples_reset: bool,
    /// Spin hints by thread and pc (`FREY_HOT_FILE`): spinning retires few instructions, so
    /// it hardly shows in `samples`
    pub yield_hints: frey_gpu::fast_hash::FastMap<(u32, u32), u64>,
    /// Kernel calls by import slot, thread and return address since `FREY_HOT_FROM`
    pub import_callers: frey_gpu::fast_hash::FastMap<(u32, u32, u32), u64>,
    pub samples: frey_gpu::fast_hash::FastMap<(u32, u32), u64>,
    /// Something may have satisfied a wait since the last check (a kernel call, an interrupt
    /// event): `Scheduler::wake` reads every waiting thread's objects, so it runs only then,
    /// at a deadline, or every `WAKE_CHECK_TURNS` turns
    wake_pending: bool,
    turns: u64,
    /// The last turn ended in a yield (`run_thread`)
    yielded: bool,
    trace: import_trace::Trace,
    /// Per thread id: quanta run, instructions, host nanoseconds of its scheduler turns (the
    /// quantum plus the scheduler work around it) — where wall time goes
    pub thread_time: crate::address_map::AddressMap<(u64, u64, u64)>,
    /// Host nanoseconds in the command processor and renderer (when they had work)
    pub graphics_nanos: u64,
    /// Debug-print traps seen (`debug_print`)
    debug_prints: usize,
    /// Where host threads running guest code spent their time (`parallel`)
    pub worker_time: parallel::WorkerTime,
    /// When workers last serviced graphics and checked waits (`parallel`)
    last_housekeeping: u64,
    /// Report: the longest time between two housekeeping checks (100 ns ticks) and when (s);
    /// no check means no deadline is noticed
    pub housekeeping_gap: (u64, f32),
    housekeeping_seen: u64,
    /// Pad 0 as the host last set it, read while workers run (`run_for`)
    pub controls: Option<std::sync::Arc<std::sync::Mutex<crate::kernel::input::Controls>>>,
    /// Host worker threads and their state between runs
    workers: parallel::Workers,
    /// Kernel calls made under the workers' lock, by call site: (calls, nanoseconds held)
    pub locked_call_time: frey_gpu::fast_hash::FastMap<u32, (u64, u64)>,
    /// The longest hold of the workers' lock per call site, and the latest holds over
    /// `LONG_HOLD_NANOS` (call site or 0 for a pick, nanoseconds, seconds since start):
    /// while one is held no other worker reaches the kernel
    pub longest_hold: frey_gpu::fast_hash::FastMap<u32, (u64, f32)>,
    pub long_holds: std::collections::VecDeque<(u32, u64, f32)>,
    /// The live view's server, when started (`start_live`)
    pub live: Option<crate::live::Live>,
}

/// Presented frame times kept for reports
const PRESENT_LOG_LIMIT: usize = 1 << 20;

/// `FREY_WATCH_OBJECT=<hex pc>,<hex offset>,<hex length>[,<hex register>]`
fn watch_object() -> Option<(u32, u32, u32, u32)> {
    static SPEC: std::sync::OnceLock<Option<(u32, u32, u32, u32)>> = std::sync::OnceLock::new();
    *SPEC.get_or_init(|| {
        let text = std::env::var("FREY_WATCH_OBJECT").ok()?;
        let mut parts = text
            .split(',')
            .map(|part| u32::from_str_radix(part.trim(), 16).ok());
        // A fourth field: the register (hex), r3 without it
        Some((
            parts.next()??,
            parts.next()??,
            parts.next()??,
            parts.next().flatten().unwrap_or(3),
        ))
    })
}

/// Words printed at each register of a traced instruction (`FREY_TRACE_WORDS`, default 1)
fn traced_words() -> u32 {
    static WORDS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *WORDS.get_or_init(|| {
        std::env::var("FREY_TRACE_WORDS")
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(1)
    })
}

/// A stack's size rounded up to whole 64 KiB pages, the reservation `allocate_stack` makes
/// anyway: the thread gets all of it. Need for Speed: Most Wanted's engine threads default to
/// 4096-byte stacks (82288EE8); one is started with 0x400 bytes (from 82289054) and goes past
/// them (a 0x140-byte frame at 825BD048 with 0x120 left); the console runs it, so its stacks
/// are larger than asked. Approximation:
/// how much larger is not in a source we hold (with stacks in the system data window an
/// overflow wrote over the blocks below it, unnoticed)
fn stack_bytes(size: u32) -> u32 {
    size.max(1).next_multiple_of(crate::memory::map::SIZE_64K)
}

/// A thread's stack of `size` bytes from the title's virtual memory (64 KiB pages, from the
/// top), committed: the console kernel keeps stacks out of the title's own allocations too, but
/// our system data window is 16 MiB, never freed, and ran out when Alone in the Dark started
/// its 35th thread (ExCreateThread stopped on a fault at 9FFDF310). Released when the thread
/// exits (`System::exit_thread`).
fn allocate_stack(
    memory: &mut GuestMemory,
    kernel: &mut Kernel,
    size: u32,
) -> Result<u32, frey_cpu::memory::MemoryFault> {
    use crate::kernel::virtual_memory::PageSize;
    let fault = |address| frey_cpu::memory::MemoryFault {
        address,
        write: true,
    };
    let base = kernel
        .virtual_memory
        .reserve(0, size, PageSize::Large, true)
        .map_err(|_| fault(0))?;
    kernel
        .virtual_memory
        .commit(memory, base, size)
        .map_err(|_| fault(base))?;
    kernel.virtual_memory.set_protect(base, PAGE_READWRITE);
    Ok(base)
}

/// Exited threads' blocks waiting before one is taken again: a just-exited thread's object may
/// still be looked at by a thread that has not closed its handle yet
const SPARE_BLOCKS_KEPT: usize = 16;

/// The oldest unreferenced blocks with no open handles, once enough wait, and the
/// index of that exited thread's record (for the new thread to take)
fn take_spare_block(kernel: &mut Kernel) -> Option<(ThreadBlock, Option<usize>)> {
    if kernel.spare_thread_blocks.len() <= SPARE_BLOCKS_KEPT {
        return None;
    }
    let position = kernel.spare_thread_blocks.iter().position(|block| {
        !kernel.thread_objects.referenced(block.kthread)
            && !kernel.handles.has_object(block.kthread)
    })?;
    let spare = kernel.spare_thread_blocks.remove(position)?;
    let record = kernel.scheduler.threads.iter().position(|thread| {
        matches!(thread.status, ThreadStatus::Exited(_)) && thread.block.kthread == spare.kthread
    });
    Some((spare, record))
}

/// PAGE_READWRITE (winnt.h): what a stack's pages allow
const PAGE_READWRITE: u32 = 0x04;

/// Creates a guest thread object (KTHREAD with its header, stack, PCR) ready to run `pc`.
pub fn create_thread(
    memory: &mut GuestMemory,
    data: &mut SystemData,
    kernel: &mut Kernel,
    stack_size: u32,
    pc: u32,
    arguments: &[u64],
    suspended: bool,
) -> Result<usize, frey_cpu::memory::MemoryFault> {
    let id = kernel.next_thread_id;
    kernel.next_thread_id += 1;
    let stack_size = stack_bytes(if stack_size == 0 {
        kernel.default_stack_size
    } else {
        stack_size
    });
    let layout = kernel.tls.layout;
    let stack_limit = allocate_stack(memory, kernel, stack_size)?;
    let (spare, record) = match take_spare_block(kernel) {
        Some((block, record)) => (Some(block), record),
        None => (None, None),
    };
    let block = ThreadBlock::create(
        memory,
        data,
        spare,
        stack_limit,
        stack_size,
        id,
        pc,
        &layout,
    )?;
    objects::initialize(memory, block.kthread, ObjectType::Thread, 0)?;
    kernel.thread_objects.register(block.kthread);
    if kernel.title_process == 0 {
        use crate::kernel::layout::process;
        kernel.title_process = data.allocate(memory, process::SIZE)?;
        memory.write_u32(
            kernel.title_process + process::THREAD_QUANTUM,
            process::DEFAULT_THREAD_QUANTUM,
        )?;
    }
    memory.write_u32(
        block.kthread + crate::kernel::layout::thread::PROCESS,
        kernel.title_process,
    )?;
    let mut state = ThreadState {
        pc,
        lr: kernel.thread_exit_stub as u64,
        vscr: VSCR_NON_JAVA,
        time_base: kernel.clock.time_base_anchor(),
        ..ThreadState::default()
    };
    state.gpr[1] = (block.stack_base - STACK_RESERVE) as u64;
    state.gpr[13] = block.pcr as u64;
    for (index, value) in arguments.iter().enumerate() {
        state.gpr[3 + index] = *value;
    }
    let handle = kernel.handles.insert(block.kthread);
    let thread = GuestThread {
        block,
        handle,
        state: Box::new(state),
        status: ThreadStatus::Ready,
        suspend_count: suspended as u32,
        priority: 0,
        affinity: 0,
        disable_boost: false,
        waiting_since: None,
        wait_stats: None,
        backoff_until: 0,
        tick_wait: None,
        poll_until: 0,
        quantum_ends: [crate::kernel::scheduler::SpinEnd::default();
            crate::kernel::scheduler::SPIN_WINDOW],
        quantum_end_count: 0,
        recent_ends: Default::default(),
        quanta: 0,
        held_for: None,
        recent_end_count: 0,
        running: false,
        satisfied_wait: None,
    };
    // The exited thread whose blocks these were gives up its record too, so the thread list
    // (walked by every scheduler pass) stays as long as the live threads and the spares
    Ok(match record {
        Some(index) => {
            kernel.scheduler.threads[index] = thread;
            index
        }
        None => kernel.scheduler.spawn(thread),
    })
}

/// The frame hot spots count from (env `FREY_HOT_FROM`; never started over without it)
fn hot_from() -> u64 {
    static FROM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FROM.get_or_init(|| {
        std::env::var("FREY_HOT_FROM")
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(u64::MAX)
    })
}

impl System {
    /// Starts the live view on 127.0.0.1:`port` (`live`) with the first watches (`;`-separated)
    pub fn start_live(&mut self, port: u16, watches: &str) -> std::io::Result<()> {
        let view = self.memory.view();
        let registers = self.memory.gpu_registers.clone();
        self.live = Some(crate::live::Live::start(port, view, registers, watches)?);
        Ok(())
    }

    /// Host time spent on GPU commands and the renderer: the GPU thread's busy time when it
    /// runs, else the system loop's time servicing graphics
    pub fn graphics_busy_nanos(&self) -> u64 {
        match &self.kernel.graphics.gpu_thread {
            Some(thread) => thread.busy_nanos(),
            None => self.graphics_nanos,
        }
    }

    /// Loads `xex`; `disc` is the game's volume, mounted as the disc device.
    /// The executable the title asked to start in its place, once it stopped for it
    /// (XamLoaderLaunchTitle): read through the title's file system (a path without a device
    /// is on `game:`), with its launch data. None when the title asked for nothing; the reason
    /// when the executable cannot be read.
    pub fn take_launch(&mut self) -> Option<Result<Launch, String>> {
        let path = self.kernel.launch_request.take()?;
        let guest = match path.contains(':') || path.starts_with('\\') {
            true => path.clone(),
            false => format!("game:\\{path}"),
        };
        let Some(resolved) = self.kernel.files.resolve(&guest) else {
            return Some(Err(format!("{path}: no device holds it")));
        };
        let xex = resolved
            .volume
            .open(&resolved.path)
            .and_then(|file| Xex::read(file.as_ref()))
            .map_err(|error| format!("{path}: {error}"));
        Some(xex.map(|xex| Launch {
            xex,
            path,
            disc: self.kernel.files.disc(),
            launch_data: self.kernel.launch_data.take(),
            packages: self.kernel.files.content.keep(),
        }))
    }

    /// Loads an executable a title started in its place (`take_launch`), its launch data set
    pub fn load_launch(launch: Launch) -> Result<Self, LoadError> {
        let mut system = Self::load(&launch.xex, launch.disc)?;
        system.kernel.launch_data = launch.launch_data;
        system.kernel.files.content.adopt(launch.packages);
        Ok(system)
    }

    pub fn load(
        xex: &Xex,
        disc: Option<std::sync::Arc<dyn frey_formats::volume::Volume>>,
    ) -> Result<Self, LoadError> {
        let mut memory = GuestMemory::new();
        crate::kernel::video::initialize_display_registers(&mut memory.gpu_registers);
        let mut data = SystemData::default();

        // The title starts as its title update makes it, when the host has one
        let host_packages = crate::kernel::dlc::from_host();
        let (update, update_log) = crate::kernel::title_update::apply(&host_packages, xex);
        let executable = update
            .as_ref()
            .and_then(|update| update.executable.as_ref())
            .unwrap_or(xex);
        let mut image = loader::load(executable, &mut memory, &mut data)?;
        let mut enhancement_log = Vec::new();
        let enhancements =
            crate::enhancements::apply(&image, &mut memory, &mut data, &mut enhancement_log);

        let exit_stub = data.allocate_code(&mut memory, 8)?;
        memory.write_u32(exit_stub, SC)?;
        memory.write_u32(exit_stub + 4, BLR)?;
        // Critical sections as the console's kernel runs them: guest code, the kernel only
        // when contended (`critical_section_routines`)
        let section_routines = SectionRoutines::install(&mut memory, &mut data)?;
        let routed: Vec<(u32, Import)> = image
            .thunks
            .iter()
            .map(|(&site, import)| (site, import.clone()))
            .collect();
        for (site, import) in routed {
            if let Some(Some(call)) =
                section_routines.route_thunk(&mut memory, site, &import.library, import.name)?
            {
                image.thunks.insert(call, import);
            }
        }

        let mut kernel = Kernel {
            thread_exit_stub: exit_stub,
            default_stack_size: image.stack_size,
            next_thread_id: 1,
            tls: crate::kernel::tls::Tls::new(image.tls),
            files: disc
                .map(crate::kernel::files::FileSystem::with_disc)
                .unwrap_or_default(),
            ..Kernel::default()
        };
        kernel.log.extend(update_log);
        kernel.log.extend(enhancement_log);
        if let Some(update) = update {
            kernel.attach_title_update(update.volume);
        }
        kernel.variables =
            crate::kernel::variables::initialize(&image, image.module_handle, &mut memory)?;
        kernel.attach_user_storage(crate::kernel::user_storage::from_host(), image.title_id);
        kernel.attach_dlc(&host_packages, image.title_id);
        let (language, note) = crate::kernel::xconfig::language_from_host();
        kernel.log.extend(note);
        // A language the disc has no files for moves to one it has
        let on_disc = kernel
            .files
            .disc()
            .map(|disc| crate::kernel::disc_language::languages(disc.as_ref()))
            .unwrap_or_default();
        let (language, note) = crate::kernel::disc_language::checked(language, &on_disc);
        kernel.language = crate::kernel::xconfig::ConsoleLanguage(language);
        kernel.log.extend(note);
        create_thread(
            &mut memory,
            &mut data,
            &mut kernel,
            image.stack_size,
            image.entry_point,
            &[],
            false,
        )?;

        let mut imports = Vec::new();
        let mut import_by_site = crate::address_map::AddressMap::default();
        for (&site, import) in &image.thunks {
            let function = import
                .name
                .and_then(|name| hle::find(&import.library, name));
            import_by_site.insert(site, imports.len());
            imports.push(ImportSlot {
                import: import.clone(),
                function,
                calls: 0,
            });
        }
        // Every import the title links that has no implementation, at once: a call to one
        // stops the run, and finding them one stop at a time cost a run each
        let mut missing: Vec<(u32, String)> = image
            .thunks
            .iter()
            .filter(|(_, import)| {
                import
                    .name
                    .and_then(|name| hle::find(&import.library, name))
                    .is_none()
            })
            .map(|(&site, import)| (site, import.display_name()))
            .collect();
        missing.sort();
        let missing: Vec<String> = missing
            .into_iter()
            .map(|(site, name)| format!("{name} (thunk {site:08X})"))
            .collect();
        if !missing.is_empty() {
            eprintln!(
                "warning: {} imports without an implementation (a call stops the run): {}",
                missing.len(),
                missing.join(", ")
            );
        }
        memory.attach_gpu_readback(kernel.graphics.processor.clone());
        let workers = parallel::Workers::for_image(&memory, &image);
        Ok(Self {
            memory,
            section_routines,
            data,
            image,
            kernel,
            cpu: Jit::new(),
            imports,
            import_by_site,
            retired_instructions: 0,
            trace: import_trace::Trace::from_env(),
            thread_time: Default::default(),
            graphics_nanos: 0,
            debug_prints: 0,
            worker_time: Default::default(),
            last_housekeeping: 0,
            housekeeping_gap: (0, 0.0),
            housekeeping_seen: 0,
            workers,
            locked_call_time: Default::default(),
            longest_hold: Default::default(),
            long_holds: Default::default(),
            controls: None,
            live: None,
            samples: Default::default(),
            samples_reset: false,
            yield_hints: Default::default(),
            import_callers: Default::default(),
            wake_pending: true,
            turns: 0,
            yielded: false,
            enhancements,
        })
    }

    pub fn interpreter(&self) -> &Interpreter<GuestMemory> {
        self.cpu.interpreter()
    }

    pub fn cpu(&self) -> &Jit<GuestMemory> {
        &self.cpu
    }

    /// The title's first thread.
    pub fn main_thread(&self) -> &GuestThread {
        &self.kernel.scheduler.threads[0]
    }

    /// Runs the guest threads for at most `max_steps` instructions in total.
    /// Return addresses of a guest thread's calls, innermost first: the back chain from r1
    /// (each frame's word 0 is the caller's r1) and the link register each function saved at
    /// -8 of its caller's frame (the Xbox 360 prologue: mflr r12, stw r12,-8(r1), stwu).
    pub fn backtrace(&mut self, thread_index: usize) -> Vec<u32> {
        const FRAMES: usize = 16;
        const SAVED_LINK: u32 = 8;
        use frey_cpu::memory::Memory;
        let mut frames = Vec::new();
        let Some(thread) = self.kernel.scheduler.threads.get(thread_index) else {
            return frames;
        };
        let mut frame = thread.state.gpr[1] as u32;
        for _ in 0..FRAMES {
            let Ok(caller) = self.memory.read_u32(frame) else {
                break;
            };
            if caller <= frame || caller == 0 {
                break;
            }
            let Ok(link) = self.memory.read_u32(caller - SAVED_LINK) else {
                break;
            };
            frames.push(link);
            frame = caller;
        }
        frames
    }

    /// Moves the command processor (with its renderer, installed by now) to its own thread
    /// (`gpu_thread`).
    pub fn start_gpu_thread(&mut self) {
        if self.kernel.graphics.gpu_thread.is_some() {
            return;
        }
        let view = self.memory.gpu_view();
        let thread =
            crate::gpu_thread::GpuThread::start(self.kernel.graphics.processor.clone(), view);
        self.memory.gpu_kick = thread.thread();
        if let Some(queue) = thread.readback_queue() {
            self.memory.attach_gpu_readback_queue(queue);
        }
        self.kernel.graphics.gpu_thread = Some(thread);
    }

    pub fn run(&mut self, max_steps: u64) -> Stop {
        self.memory.mark_watched_range();
        // Guest threads on several host threads (`parallel`): needs the GPU on its own thread
        if parallel::enabled() && self.kernel.graphics.gpu_thread.is_some() {
            return self.run_parallel(max_steps);
        }
        let mut steps = 0u64;
        // The thread of the previous turn and when that turn began (host ns)
        let mut previous: Option<(u32, u64, u64)> = None;
        // The thread and instruction count of the last turn (kept after `previous` is booked)
        let mut last_turn: Option<(u32, u64)> = None;
        loop {
            if steps >= max_steps {
                return Stop::StepLimit;
            }
            self.kernel.clock.refresh();
            let graphics_began = self.kernel.clock.elapsed_nanos();
            if let Some((thread, began, instructions)) = previous.take() {
                last_turn = Some((thread, instructions));
                let entry = self.thread_time.entry(thread).or_default();
                entry.0 += 1;
                entry.1 += instructions;
                entry.2 += self.kernel.clock.elapsed_nanos().saturating_sub(began);
            }
            let now = self.kernel.clock.system_time();
            // (With the GPU thread the processor runs there: nothing to time here)
            let pending = self.kernel.graphics.gpu_thread.is_none()
                && self.kernel.graphics.processor().has_work(&mut self.memory);
            if let Err(fault) = self.service_graphics(now) {
                return Stop::Cpu {
                    exit: Exit::MemoryFault(fault),
                    pc: 0,
                    thread: 0,
                };
            }
            if pending {
                // The command processor and renderer ran: their host time apart from threads
                self.kernel.clock.refresh();
                self.graphics_nanos += self.kernel.clock.elapsed_nanos() - graphics_began;
            }
            self.turns += 1;
            let due = [
                self.kernel.timers.earliest(),
                self.kernel.scheduler.earliest_deadline(),
            ]
            .into_iter()
            .flatten()
            .any(|deadline| deadline <= now);
            let woken = if std::mem::take(&mut self.wake_pending)
                || due
                || self.turns % WAKE_CHECK_TURNS == 0
            {
                self.kernel
                    .timers
                    .fire(&mut self.memory, now)
                    .and_then(|()| self.kernel.service_signin(&mut self.memory))
                    .and_then(|()| self.kernel.scheduler.wake(&mut self.memory, now))
            } else {
                Ok(())
            };
            if let Err(fault) = woken {
                return Stop::Cpu {
                    exit: Exit::MemoryFault(fault),
                    pc: 0,
                    thread: 0,
                };
            }
            let Some(index) = self.kernel.scheduler.next_runnable(now) else {
                // Nothing to run: sleep until the next event (a deadline, a timer, the vertical
                // blank) or until the GPU thread wakes this one (interrupts, finished packets)
                match self.next_event_time() {
                    Some(deadline) => {
                        let wait = deadline.saturating_sub(now) / TICKS_PER_MICROSECOND;
                        std::thread::park_timeout(Duration::from_micros(wait));
                        continue;
                    }
                    None if self.kernel.graphics.gpu_thread.is_some() => {
                        std::thread::park();
                        continue;
                    }
                    None => return Stop::Deadlock,
                }
            };
            // A thread spinning on Sleep(0) alone: as the console would, it gets nothing new
            // until an event (deadline, timer, vblank, interrupt), so the host sleeps until the
            // nearest one instead of turning the loop
            if let Some((previous_thread, instructions)) = last_turn {
                let thread_id = self.kernel.scheduler.threads[index].block.id;
                // Only with the GPU on its own thread: otherwise this loop is what runs the GPU
                if self.yielded
                    && previous_thread == thread_id
                    && instructions <= IDLE_TURN_INSTRUCTIONS
                    && self.kernel.scheduler.runnable_count() == 1
                    && self.kernel.graphics.gpu_thread.is_some()
                {
                    let nearest = self.next_event_time().unwrap_or(u64::MAX);
                    // At most IDLE_WAIT_LIMIT: Sleep(0) alone does not prove the thread only
                    // waits (it may count or work between yields); with no event at all the
                    // wait had no end but the GPU thread's next wake-up
                    let wait =
                        Duration::from_micros(nearest.saturating_sub(now) / TICKS_PER_MICROSECOND)
                            .min(IDLE_WAIT_LIMIT);
                    // Until the nearest event, or the GPU thread's wake-up (finished packets,
                    // interrupts): what such a thread polls for
                    if !wait.is_zero() {
                        std::thread::park_timeout(wait);
                    }
                }
            }
            let budget = quantum().min(max_steps - steps);
            let began = self.kernel.clock.elapsed_nanos();
            let thread_id = self.kernel.scheduler.threads[index].block.id;
            self.kernel.scheduler.threads[index].dispatched();
            let (ran, stop) = self.run_thread(index, budget);
            self.log_traced_pcs(thread_id);
            let thread = &mut self.kernel.scheduler.threads[index];
            let idle_yield = self.yielded && ran <= IDLE_TURN_INSTRUCTIONS;
            let spinning =
                spinning_after_turn(thread, &self.memory, ran, budget, idle_yield, false);
            thread.backoff_until = if spinning {
                now + SPIN_BACKOFF_TICKS
            } else {
                0
            };
            previous = Some((thread_id, began, ran));
            steps += ran;
            if let Some(stop) = stop {
                return stop;
            }
        }
    }

    fn next_event_time(&self) -> Option<u64> {
        self.next_device_event()
            .into_iter()
            .chain(self.kernel.scheduler.earliest_deadline())
            .min()
    }

    /// A vertical blank can wake guest code only with an interrupt callback.
    fn next_device_event(&self) -> Option<u64> {
        let graphics = &self.kernel.graphics;
        [
            self.kernel.timers.earliest(),
            graphics.interrupt_callback.map(|_| graphics.next_vblank),
        ]
        .into_iter()
        .flatten()
        .min()
    }

    fn refresh_time_stamp(&mut self, now: u64) -> Result<(), frey_cpu::memory::MemoryFault> {
        if let Some(bundle) = self.kernel.variables.time_stamp_bundle {
            let since_boot = self.kernel.clock.interrupt_time();
            crate::kernel::variables::refresh_time_stamp(
                &mut self.memory,
                bundle,
                since_boot,
                now,
            )?;
        }
        Ok(())
    }

    /// Runs the GPU command processor and queues interrupts (CP packets, vertical blanks).
    fn service_graphics(&mut self, now: u64) -> Result<(), frey_cpu::memory::MemoryFault> {
        self.refresh_time_stamp(now)?;
        let graphics = &mut self.kernel.graphics;
        let frames_before = graphics.last_frames;
        let (raised, frames) = match &graphics.gpu_thread {
            Some(thread) => (thread.take_interrupts(), thread.frames()),
            None => {
                let mut processor = graphics.processor.lock().unwrap_or_else(|e| e.into_inner());
                let progress = processor.process(&mut self.memory);
                // Where the command processor waits, for reports
                let key = match progress {
                    frey_gpu::command_processor::Progress::Idle => None,
                    frey_gpu::command_processor::Progress::Waiting => processor.waiting_on,
                };
                *graphics.processor_states.entry(key).or_default() += 1;
                (processor.take_interrupts(), processor.frames)
            }
        };
        graphics.last_frames = frames;
        if graphics.last_frames != frames_before && graphics.present_times.len() < PRESENT_LOG_LIMIT
        {
            graphics
                .present_times
                .push(self.kernel.clock.elapsed_nanos());
        }
        if let Some(live) = self.live.as_mut() {
            let imports = &self.imports;
            let guest_seconds = self.kernel.clock.elapsed_nanos() as f64 / 1e9;
            live.publish(frames, guest_seconds, || {
                imports
                    .iter()
                    .filter(|slot| slot.calls > 0)
                    .map(|slot| (slot.import.display_name(), slot.calls))
                    .collect()
            });
        }
        // An INTERRUPT packet's payload is a mask of the processors to interrupt: the
        // handler runs once on each (Beyond Good & Evil HD's handler clears its processor's
        // bit in a word the command stream then waits on, 826D3B30)
        for mask in raised {
            let targets = mask & graphics::PROCESSOR_MASK;
            if targets == 0 {
                let processor = graphics.interrupt_processor;
                graphics
                    .pending
                    .push_back((graphics::SOURCE_COMMAND_PROCESSOR, processor));
            }
            for processor in 0..graphics::PROCESSORS {
                if targets & (1 << processor) != 0 {
                    graphics
                        .pending
                        .push_back((graphics::SOURCE_COMMAND_PROCESSOR, processor));
                }
            }
        }
        if graphics.interrupt_callback.is_some() && now >= graphics.next_vblank {
            let processor = graphics.interrupt_processor;
            graphics
                .pending
                .push_back((graphics::SOURCE_VBLANK, processor));
            graphics.vblanks += 1;
            // Advance on the vblank grid in the same phase, coalescing missed vblanks after a
            // late turn into one interrupt. `FREY_VBLANK_HZ` (`vblank_ticks != 0`) overrides
            // display sync; otherwise use the panel's measured refresh (`display_sync`), else 60 Hz.
            let period = match graphics.vblank_ticks {
                0 => display_sync::vblank_period_ticks().unwrap_or(graphics::VBLANK_TICKS),
                ticks => ticks,
            };
            let missed = (now - graphics.next_vblank) / period + 1;
            graphics.next_vblank += missed * period;
        }
        if !graphics.pending.is_empty() && graphics.interrupt_event != 0 {
            let _held = self
                .kernel
                .scheduler
                .contended
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            objects::set_signal_state(&mut self.memory, graphics.interrupt_event, 1)?;
            self.wake_pending = true;
        }
        Ok(())
    }

    /// Notes the ANSI_STRING (length, maximum, buffer) a debug print passes in r3
    fn debug_print(&mut self, state: &ThreadState) {
        if self.debug_prints >= DEBUG_PRINTS_NOTED {
            return;
        }
        self.debug_prints += 1;
        let string = state.gpr[3] as u32;
        let text = (|| {
            let length = self.memory.read_u16(string).ok()?;
            let buffer = self.memory.read_u32(string + 4).ok()?;
            let mut bytes = vec![0u8; length.min(512) as usize];
            self.memory.read(buffer, &mut bytes).ok()?;
            Some(String::from_utf8_lossy(&bytes).trim().to_string())
        })()
        .unwrap_or_else(|| format!("(unreadable string at {string:08X})"));
        self.kernel.log.push(format!("debug print: {text}"));
    }

    /// Runs thread `index` for up to `budget` instructions.
    fn run_thread(&mut self, index: usize, budget: u64) -> (u64, Option<Stop>) {
        let mut state = std::mem::take(&mut self.kernel.scheduler.threads[index].state);
        state.time_base = self.kernel.clock.time_base_anchor();
        let thread_id = self.kernel.scheduler.threads[index].block.id;
        let before = state.retired_instructions;
        let mut stop = None;
        let mut steps = 0;
        self.yielded = false;
        while steps < budget {
            let (ran, exit) = self.cpu.run(&mut state, &mut self.memory, budget - steps);
            steps += ran;
            let Some(exit) = exit else {
                break;
            };
            if !exit.after_instruction() {
                steps += 1;
            }
            // The priority hint costs part of the quantum rather than all of it: spin delays
            // issue dozens in a row (Fable II: 4 x 8 per pause), and ending the quantum on each
            // spent the host on scheduling (153 million 3-instruction turns a minute)
            if exit == Exit::Yield {
                steps += YIELD_HINT_COST;
                *self.yield_hints.entry((thread_id, state.pc)).or_default() += 1;
                if steps >= budget {
                    self.yielded = true;
                    break;
                }
                continue;
            }
            // twi 31,r0,20: the debug-print service (DbgPrint, an ANSI_STRING* in r3). Without
            // a debugger the console goes on; the text is noted (Fable II's Bink warning,
            // 82CCA3F0)
            if exit
                == (Exit::Trap {
                    word: DEBUG_PRINT_TRAP,
                })
            {
                self.debug_print(&state);
                state.pc = state.pc.wrapping_add(4);
                continue;
            }
            let Exit::SystemCall { .. } = exit else {
                stop = Some(Stop::Cpu {
                    exit,
                    pc: state.pc,
                    thread: thread_id,
                });
                break;
            };
            let call_site = state.pc.wrapping_sub(4);
            if call_site == self.kernel.thread_exit_stub {
                let code = state.gpr[3] as u32;
                stop = self.exit_thread(index, code);
                break;
            }
            match self.call_import(index, &mut state, call_site) {
                AfterCall::Continue => {}
                AfterCall::EndQuantum => {
                    self.yielded = matches!(
                        self.kernel.scheduler.threads[index].status,
                        ThreadStatus::Ready
                    );
                    break;
                }
                AfterCall::Stop(reason) => {
                    stop = Some(reason);
                    break;
                }
            }
        }
        self.retired_instructions += state.retired_instructions - before;
        // Weighted by the instructions of the quantum: where time goes, not where quanta end
        // FREY_HOT_FROM=<frame>: hot spots of what runs from that frame on (a level, not its load)
        if !self.samples_reset && self.kernel.graphics.frames() >= hot_from() {
            self.samples.clear();
            self.yield_hints.clear();
            self.samples_reset = true;
        }
        *self.samples.entry((thread_id, state.pc)).or_default() +=
            state.retired_instructions - before;
        // Debugging (env FREY_REGS_AT=<hex pc>): a thread's registers the first few times a
        // quantum ends there — the state of a loop the hot spots point at
        static REGS_AT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        static REGS_PRINTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if let Some(at) = *REGS_AT.get_or_init(|| {
            std::env::var("FREY_REGS_AT")
                .ok()
                .and_then(|v| u32::from_str_radix(&v, 16).ok())
        }) {
            if state.pc == at && REGS_PRINTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3
            {
                let gprs: Vec<String> = (0..32)
                    .map(|i| format!("r{i}={:08X}", state.gpr[i] as u32))
                    .collect();
                println!("regs at {at:08X} thread {thread_id}: {}", gprs.join(" "));
            }
        }
        self.kernel.scheduler.threads[index].state = state;
        (steps, stop)
    }

    /// Ends thread `index`: its object becomes signaled; the main thread ends the run.
    fn exit_thread(&mut self, index: usize, code: u32) -> Option<Stop> {
        self.wake_pending = true;
        let block = self.kernel.scheduler.threads[index].block;
        self.kernel.scheduler.threads[index].cancel_tick_wait();
        self.kernel.scheduler.threads[index].status = ThreadStatus::Exited(code);
        // Its stack goes back to the title's virtual memory: nothing runs on it any more (the
        // thread object stays for its handles)
        if index != 0 {
            let _ = self
                .kernel
                .virtual_memory
                .release(&mut self.memory, block.stack_limit);
        }
        let kernel = &mut self.kernel;
        if let Err(fault) = kernel.thread_objects.exit(
            &mut self.memory,
            &mut self.data,
            &mut kernel.handles,
            block,
            code,
        ) {
            return Some(Stop::Cpu {
                exit: Exit::MemoryFault(fault),
                pc: 0,
                thread: index as u32,
            });
        }
        if index != 0 {
            kernel.spare_thread_blocks.push_back(block);
        }
        (index == 0).then_some(Stop::Exited(code))
    }

    /// Debugging (`FREY_TRACE_PC`): the traced instructions thread `thread_id` ran in its
    /// turn, with their registers and the word each points at (when mapped), into the kernel log (the first TRACED_PC_LINES; the parallel
    /// run keeps them in the journal instead)
    fn log_traced_pcs(&mut self, thread_id: u32) {
        // At most FREY_TRACE_LIMIT lines (shared with import tracing)
        for record in frey_cpu::jit::trace::take_traces() {
            if !self.trace.note_instruction() {
                continue;
            }
            // Debugging (env FREY_WATCH_OBJECT=<hex pc>,<hex offset>,<hex length>): writes to
            // that part of the object r3 holds at the traced pc are watched from then on
            if let Some((pc, offset, length, register)) = watch_object() {
                if record.pc == pc {
                    let index = frey_cpu::jit::trace::REGISTERS
                        .iter()
                        .position(|&r| r as u32 == register);
                    let start =
                        record.registers[index.expect("a traced register")].wrapping_add(offset);
                    if crate::memory::watched::range().map(|range| range.0) != Some(start) {
                        crate::memory::watched::set_range(start, start + length);
                        self.memory.mark_watched_range();
                    }
                }
            }
            // Debugging (env FREY_TRACE_PEEK=<reg>:<hex offset>[:<hex offset>...],...): at each
            // traced instruction the four floats at register + offsets (a pointer at each
            // offset but the last)
            if let Ok(spec) = std::env::var("FREY_TRACE_PEEK") {
                for chain in spec.split(',') {
                    let mut parts = chain.split(':');
                    let register: u32 = parts.next().and_then(|r| r.parse().ok()).unwrap_or(0);
                    let index = frey_cpu::jit::trace::REGISTERS
                        .iter()
                        .position(|&r| r as u32 == register);
                    let Some(index) = index else { continue };
                    let mut at = record.registers[index];
                    let offsets: Vec<u32> = parts
                        .filter_map(|o| u32::from_str_radix(o, 16).ok())
                        .collect();
                    for (place, offset) in offsets.iter().enumerate() {
                        at = at.wrapping_add(*offset);
                        if place + 1 < offsets.len() {
                            at = self.memory.read_u32(at).unwrap_or(0);
                        }
                    }
                    let floats: Vec<f32> = (0..4)
                        .map(|i| f32::from_bits(self.memory.read_u32(at + 4 * i).unwrap_or(0)))
                        .collect();
                    eprintln!(
                        "peek pc {:08X} {chain} at {at:08X}: {floats:?} t {:.2}",
                        record.pc,
                        record.nanos as f64 / 1e9
                    );
                }
            }
            let registers: Vec<String> = frey_cpu::jit::trace::REGISTERS
                .iter()
                .zip(record.registers)
                .map(|(register, value)| {
                    let words: Vec<String> = (0..traced_words())
                        .map_while(|index| self.memory.read_u32(value.wrapping_add(4 * index)).ok())
                        .map(|word| format!("{word:08X}"))
                        .collect();
                    match words.is_empty() {
                        true => format!("r{register} {value:08X}"),
                        false => format!("r{register} {value:08X} [{}]", words.join(" ")),
                    }
                })
                .collect();
            self.kernel.log.push(format!(
                "pc {:08X} thread {thread_id}: {} lr {:08X} at {:.2} s",
                record.pc,
                registers.join(" "),
                record.lr,
                record.nanos as f64 / 1e9
            ));
        }
    }

    /// Runs the HLE function behind the thunk at `call_site` for thread `index`.
    /// Where the workers' lock time went, for reports: picks and give-backs, then the kernel
    /// calls that held it longest, by name
    /// Guest waits on objects that ended by their deadline, most time first: a long wait that
    /// times out means the wake-up it waited for never came (or came late)
    pub fn timeout_report(&self) -> Vec<String> {
        /// Places listed
        const LISTED: usize = 12;
        let mut waits: Vec<_> = self
            .kernel
            .scheduler
            .wait_profile
            .iter()
            .filter(|(_, totals)| totals.timeouts > 0)
            .collect();
        waits.sort_by_key(|(_, totals)| std::cmp::Reverse(totals.timeout_ticks));
        let ms = |ticks: u64| ticks as f64 / 10_000.0;
        let mut lines = vec![format!(
            "guest waits ended by timeout (thread, call, caller: timed out / all, ms timed out, longest wait ms, latest past deadline ms, over 10 ms late); longest time between deadline checks {:.1} ms at {:.1} s:",
            ms(self.housekeeping_gap.0),
            self.housekeeping_gap.1
        )];
        for ((thread, call, caller), t) in waits.iter().take(LISTED) {
            lines.push(format!(
                "  thread {thread:>2} {call:08X} {caller:08X}: {} / {}, {:.0} ms, longest {:.1} ms, late {:.1} ms, {} late",
                t.timeouts,
                t.count,
                ms(t.timeout_ticks),
                ms(t.longest),
                ms(t.late_longest),
                t.late_over_10ms
            ));
        }
        // The long waits with when they ended (seconds since start), for the long frames' times
        let started = self.kernel.clock.system_time() - self.kernel.clock.elapsed_nanos() / 100;
        lines.push(
            "guest waits of 100 ms to 1 s, last ones (thread call caller: ms, status, ended at s):"
                .into(),
        );
        for &(thread, call, caller, ticks, status, end) in &self.kernel.scheduler.long_waits {
            lines.push(format!(
                "  thread {thread:>2} {call:08X} {caller:08X}: {:.1} ms, {status:X}, at {:.1} s",
                ms(ticks),
                (end - started) as f64 / 1e7
            ));
        }
        lines
    }

    /// What a kernel-lock hold site is: an import's name, the pick, or an internal address
    pub fn site_name(&self, site: u32) -> String {
        match self.import_by_site.get(&site) {
            Some(&slot) => self.imports[slot].import.display_name().to_string(),
            None if site == 0 => "pick (housekeeping: timers, waits, interrupts)".to_string(),
            None => format!("internal {site:08X}"),
        }
    }

    pub fn lock_report(&self) -> Vec<String> {
        use std::sync::atomic::Ordering::Relaxed;
        /// Calls listed
        const LISTED: usize = 14;
        let time = &self.worker_time;
        let seconds = |nanos: u64| nanos as f64 / 1e9;
        let mut lines = vec![format!(
            "kernel lock: picks {} ({} found nothing) {:.4} s, give-backs {:.4} s",
            time.picks.load(Relaxed) + time.idle_picks.load(Relaxed),
            time.idle_picks.load(Relaxed),
            seconds(time.locked_picks.load(Relaxed)),
            seconds(time.locked_finishes.load(Relaxed)),
        )];
        lines.push(format!(
            "quanta ended for a thread of a higher priority: {}",
            parallel::preemptions()
        ));
        let name_of = |site: u32| match self.import_by_site.get(&site) {
            Some(&slot) => self.imports[slot].import.display_name().to_string(),
            None if site == 0 => "pick (housekeeping: timers, waits, interrupts)".to_string(),
            None => format!("internal {site:08X}"),
        };
        let mut longest: Vec<(String, u64, f32)> = Default::default();
        for (&site, &(nanos, at)) in &self.longest_hold {
            let name = name_of(site);
            match longest.iter_mut().find(|(known, ..)| *known == name) {
                Some(entry) if entry.1 >= nanos => {}
                Some(entry) => (entry.1, entry.2) = (nanos, at),
                None => longest.push((name, nanos, at)),
            }
        }
        longest.sort_by_key(|(_, nanos, _)| std::cmp::Reverse(*nanos));
        lines.push(format!(
            "kernel lock, longest single holds: {}",
            longest
                .iter()
                .take(8)
                .map(|(name, nanos, at)| format!(
                    "{name} {:.2} ms at {at:.1} s",
                    *nanos as f64 / 1e6
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        lines.push(format!(
            "kernel lock holds over {:.1} ms (latest {}):",
            LONG_HOLD_NANOS as f64 / 1e6,
            self.long_holds.len()
        ));
        for &(site, nanos, at) in &self.long_holds {
            lines.push(format!(
                "  {at:8.2} s  {:6.2} ms  {}",
                nanos as f64 / 1e6,
                name_of(site)
            ));
        }
        let mut by_name: frey_gpu::fast_hash::FastMap<String, (u64, u64)> = Default::default();
        for (site, &(calls, nanos)) in &self.locked_call_time {
            let name = match self.import_by_site.get(site) {
                Some(&slot) => self.imports[slot].import.display_name().to_string(),
                None => format!("internal {site:08X}"),
            };
            let entry = by_name.entry(name).or_default();
            entry.0 += calls;
            entry.1 += nanos;
        }
        let mut calls: Vec<_> = by_name.into_iter().collect();
        calls.sort_by_key(|(_, (_, nanos))| std::cmp::Reverse(*nanos));
        let total: u64 = calls.iter().map(|(_, (_, nanos))| nanos).sum();
        lines.push(format!(
            "kernel calls under the lock: {:.1} s in all, longest:",
            seconds(total)
        ));
        for (name, (count, nanos)) in calls.into_iter().take(LISTED) {
            lines.push(format!(
                "  {:>8.2} s  {count:>10} x {:>6.1} µs  {name}",
                seconds(nanos),
                nanos as f64 / 1e3 / count.max(1) as f64
            ));
        }
        lines.extend(fast_calls::mutant_report());
        lines
    }

    /// The critical sections threads wait for, for the report of a run that stopped
    pub fn critical_section_waits(&mut self) -> Vec<String> {
        hle::critical_section_waits(&mut self.memory, &self.kernel)
    }

    fn call_import(&mut self, index: usize, state: &mut ThreadState, call_site: u32) -> AfterCall {
        let thread_id = self.kernel.scheduler.threads[index].block.id;
        if let Some(function) = self.kernel.internal_calls.get(&call_site).copied() {
            self.wake_pending = true;
            return self.finish_call(index, state, call_site, None, function, false);
        }
        let Some(&slot) = self.import_by_site.get(&call_site) else {
            self.wake_pending = true;
            return AfterCall::Stop(Stop::Cpu {
                exit: Exit::SystemCall { level: 0 },
                pc: call_site,
                thread: thread_id,
            });
        };
        let entry = &mut self.imports[slot];
        // Pure queries cannot ready another thread. Preserve a wake requested earlier: an
        // event signal followed by a query must still reach the next scheduler check.
        // Calls that ready threads only through an object's signal: decided after the call
        let signals_before =
            wake::signals_only(&entry.import).then(crate::kernel::objects::signals);
        if signals_before.is_none() {
            self.wake_pending |= wake::may_signal_waiters(&entry.import);
        }
        entry.calls += 1;
        let (calls, function) = (entry.calls, entry.function);
        let traced = self
            .trace
            .select_import(entry.import.name, calls, &self.kernel.files.log);
        if traced {
            let name = self.imports[slot].import.display_name();
            let callers: Vec<String> = self
                .guest_callers(state)
                .iter()
                .map(|address| format!("{address:08X}"))
                .collect();
            self.kernel.log.push(format!(
                "trace {:.3} s {name}: thread {thread_id} r3-r6 {:08X} {:08X} {:08X} {:08X} calls {}",
                self.kernel.clock.elapsed_nanos() as f64 / 1e9,
                state.gpr[3] as u32,
                state.gpr[4] as u32,
                state.gpr[5] as u32,
                state.gpr[6] as u32,
                callers.join(" ")
            ));
        }
        if self.samples_reset {
            *self
                .import_callers
                .entry((slot as u32, thread_id, state.lr as u32))
                .or_default() += 1;
        }
        let Some(function) = function else {
            return AfterCall::Stop(Stop::UnimplementedImport {
                arguments: std::array::from_fn(|i| state.gpr[3 + i]),
                caller: state.lr as u32,
                import: self.imports[slot].import.clone(),
                thread: thread_id,
            });
        };
        let swaps = self.kernel.graphics.swaps_requested;
        let after = self.finish_call(index, state, call_site, Some(slot), function, traced);
        if self.kernel.graphics.swaps_requested != swaps {
            let active = parallel::current_quantum_nanos()
                .map(|partial| self.thread_time.get(&thread_id).map_or(0, |t| t.2) + partial);
            let scheduler = &mut self.kernel.scheduler;
            scheduler
                .swaps
                .request(&mut scheduler.threads[index], state, active);
        }
        if signals_before.is_some_and(|before| before != crate::kernel::objects::signals()) {
            self.wake_pending = true;
        }
        if !self.kernel.modules.new_thunks.is_empty() {
            self.bind_module_thunks();
        }
        after
    }

    /// Return addresses of the code calling an import: LR, then the back chain from r1 (each
    /// frame's word 0 is the caller's r1, the caller's LR saved at -8 of that frame)
    fn guest_callers(&mut self, state: &ThreadState) -> Vec<u32> {
        use frey_cpu::memory::Memory;
        const FRAMES: usize = 8;
        const SAVED_LINK: u32 = 8;
        let mut callers = vec![state.lr as u32];
        let mut frame = state.gpr[1] as u32;
        while callers.len() < FRAMES {
            let Ok(caller) = self.memory.read_u32(frame) else {
                break;
            };
            if caller <= frame {
                break;
            }
            match self.memory.read_u32(caller.wrapping_sub(SAVED_LINK)) {
                Ok(link) if link != 0 => callers.push(link),
                _ => break,
            }
            frame = caller;
        }
        callers
    }

    /// Binds the thunks of modules the last call loaded (XexLoadImage) like the title's
    fn bind_module_thunks(&mut self) {
        let mut thunks = std::mem::take(&mut self.kernel.modules.new_thunks);
        let mut calls = Vec::new();
        for (site, import) in &thunks {
            // A module's routed thunks as the title's: a failed write leaves its `sc` in place
            if let Ok(Some(Some(call))) = self.section_routines.route_thunk(
                &mut self.memory,
                *site,
                &import.library,
                import.name,
            ) {
                calls.push((call, import.clone()));
            }
        }
        thunks.extend(calls);
        for (site, import) in thunks {
            let function = import
                .name
                .and_then(|name| hle::find(&import.library, name));
            self.import_by_site.insert(site, self.imports.len());
            self.imports.push(ImportSlot {
                import,
                function,
                calls: 0,
            });
        }
    }

    /// Calls `function` for thread `index` and applies its outcome; `import` names it in stops.
    fn finish_call(
        &mut self,
        index: usize,
        state: &mut ThreadState,
        call_site: u32,
        slot: Option<usize>,
        function: hle::Function,
        traced: bool,
    ) -> AfterCall {
        let thread_id = self.kernel.scheduler.threads[index].block.id;
        // Only failures need the import's description; it is cloned there, not per call
        let describe = |imports: &[ImportSlot]| {
            slot.map(|slot| imports[slot].import.clone())
                .unwrap_or_else(|| Import {
                    library: "system".into(),
                    ordinal: 0,
                    name: Some("internal call"),
                })
        };
        let mut call = Call {
            state,
            memory: &mut self.memory,
            data: &mut self.data,
            kernel: &mut self.kernel,
            image: &self.image,
        };
        let outcome = function(&mut call);
        if traced {
            let result = match &outcome {
                Ok(Outcome::Return(value)) | Ok(Outcome::Yield(value)) => format!("{value:#x}"),
                Ok(other) => format!("{other:?}"),
                Err(error) => format!("{error:?}"),
            };
            self.kernel.log.push(format!("  -> {result}"));
        }
        match outcome {
            Ok(Outcome::Return(value)) => {
                state.gpr[3] = value;
                AfterCall::Continue
            }
            Ok(Outcome::Yield(value)) => {
                state.gpr[3] = value;
                AfterCall::EndQuantum
            }
            Ok(Outcome::TailCall { target, arguments }) => {
                state.pc = target;
                for (index, value) in arguments.iter().enumerate() {
                    state.gpr[3 + index] = *value;
                }
                AfterCall::Continue
            }
            Ok(Outcome::Retry) => {
                state.pc = call_site;
                AfterCall::EndQuantum
            }
            Ok(Outcome::Wait(wait)) => {
                // The wrapper's caller too (wait wrappers are shared): its LR is saved at -8 of
                // the frame above (back chain at 0(r1))
                use frey_cpu::memory::Memory;
                let caller = self
                    .memory
                    .read_u32(state.gpr[1] as u32)
                    .and_then(|frame| self.memory.read_u32(frame.wrapping_sub(8)))
                    .unwrap_or(0);
                let since = (self.kernel.clock.system_time(), state.lr as u32, caller);
                if !wait.objects.is_empty() {
                    self.kernel
                        .scheduler
                        .contended
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .extend(wait.objects.iter().copied());
                }
                let thread = &mut self.kernel.scheduler.threads[index];
                thread.status = ThreadStatus::Waiting(wait);
                thread.waiting_since = Some(since);
                if let Some(stats) = &mut thread.wait_stats {
                    stats.begin();
                }
                AfterCall::EndQuantum
            }
            Ok(Outcome::ExitThread(code)) => match self.exit_thread(index, code) {
                Some(stop) => AfterCall::Stop(stop),
                None => AfterCall::EndQuantum,
            },
            Err(Failure::Memory(fault)) => AfterCall::Stop(Stop::ImportFailed {
                import: describe(&self.imports),
                reason: format!("guest memory fault at {:08X}", fault.address),
                thread: thread_id,
            }),
            Err(Failure::Unsupported(reason)) => AfterCall::Stop(Stop::ImportFailed {
                import: describe(&self.imports),
                reason,
                thread: thread_id,
            }),
            Err(Failure::TitleStopped(reason)) => AfterCall::Stop(Stop::TitleStopped {
                import: describe(&self.imports),
                reason,
                caller: state.lr as u32,
                thread: thread_id,
            }),
        }
    }
}

impl System {
    /// Stops the GPU thread and lets the renderer go, before another executable's system
    /// takes the device (`take_launch`): two renderers do not share one Vulkan device
    pub fn release_graphics(&mut self) {
        self.memory.gpu_kick = None;
        self.memory
            .attach_gpu_readback(self.kernel.graphics.processor.clone());
        self.kernel.graphics.gpu_thread = None;
        self.kernel.graphics.processor().renderer = None;
    }
}

impl Drop for System {
    /// The GPU thread reads guest memory: it stops before the memory goes
    fn drop(&mut self) {
        self.memory.gpu_kick = None;
        self.kernel.graphics.gpu_thread = None;
    }
}

#[cfg(test)]
mod audit_deep {
    use super::*;

    pub(super) fn empty_system() -> System {
        System {
            memory: GuestMemory::new(),
            section_routines: Default::default(),
            enhancements: Vec::new(),
            data: Default::default(),
            image: Default::default(),
            kernel: Default::default(),
            cpu: Jit::interpreter_only(),
            imports: Vec::new(),
            import_by_site: Default::default(),
            retired_instructions: 0,
            samples: Default::default(),
            samples_reset: false,
            yield_hints: Default::default(),
            import_callers: Default::default(),
            wake_pending: false,
            turns: 0,
            yielded: false,
            trace: Default::default(),
            thread_time: Default::default(),
            graphics_nanos: 0,
            debug_prints: 0,
            worker_time: Default::default(),
            last_housekeeping: 0,
            housekeeping_gap: (0, 0.0),
            housekeeping_seen: 0,
            workers: Default::default(),
            locked_call_time: Default::default(),
            longest_hold: Default::default(),
            long_holds: Default::default(),
            controls: None,
            live: None,
        }
    }

    pub(super) fn import_test_system() -> (System, ThreadState) {
        let mut system = empty_system();
        system.kernel.tls = crate::kernel::tls::Tls::new(Default::default());
        create_thread(
            &mut system.memory,
            &mut system.data,
            &mut system.kernel,
            0x1000,
            0x1000,
            &[],
            false,
        )
        .unwrap();
        let state = (*system.kernel.scheduler.threads[0].state).clone();
        (system, state)
    }

    /// Three threads of processor 0 (no affinity), all ready
    fn three_threads() -> System {
        let mut system = empty_system();
        system.memory.map(0x1000, 0x2000).unwrap();
        system.kernel.tls = crate::kernel::tls::Tls::new(Default::default());
        for _ in 0..3 {
            create_thread(
                &mut system.memory,
                &mut system.data,
                &mut system.kernel,
                4096,
                0x1000,
                &[],
                false,
            )
            .unwrap();
        }
        system
    }

    /// A worker runs the ready thread of the highest priority; equals take turns
    #[test]
    fn a_worker_picks_the_ready_thread_of_the_highest_priority() {
        const WORKERS: usize = 6;
        let mut system = three_threads();
        let scheduler = &mut system.kernel.scheduler;
        let mut cursor = 0;
        assert_eq!(
            scheduler.next_runnable_for(0, 0, WORKERS, &mut cursor),
            Some(0)
        );
        assert_eq!(
            scheduler.next_runnable_for(0, 0, WORKERS, &mut cursor),
            Some(1)
        );
        scheduler.threads[2].priority = 1;
        for _ in 0..2 {
            assert_eq!(
                scheduler.next_runnable_for(0, 0, WORKERS, &mut cursor),
                Some(2)
            );
        }
        // Not ready: the others take turns again
        scheduler.threads[2].suspend_count = 1;
        let first = scheduler.next_runnable_for(0, 0, WORKERS, &mut cursor);
        let second = scheduler.next_runnable_for(0, 0, WORKERS, &mut cursor);
        assert!(matches!(
            (first, second),
            (Some(0), Some(1)) | (Some(1), Some(0))
        ));
    }

    /// A ready thread asks for its processor's worker only when the thread running there has
    /// a lower priority; that thread is the one run in slices
    #[test]
    fn a_ready_thread_preempts_only_a_running_thread_of_a_lower_priority() {
        const WORKERS: usize = 6;
        let mut system = three_threads();
        let scheduler = &mut system.kernel.scheduler;
        scheduler.threads[0].running = true;
        assert_eq!(
            scheduler.worker_masks::<WORKERS>(0).1,
            0,
            "equal priorities"
        );
        assert!(!scheduler.outranked(0, WORKERS));
        scheduler.threads[1].priority = 2;
        assert_eq!(scheduler.worker_masks::<WORKERS>(0).1, 1);
        assert!(scheduler.outranked(0, WORKERS));
        assert!(!scheduler.outranked(1, WORKERS));
        // On another processor it preempts no one there
        scheduler.threads[1].affinity = 1 << 3;
        assert_eq!(scheduler.worker_masks::<WORKERS>(0).1, 0);
        assert!(!scheduler.outranked(0, WORKERS));
        scheduler.threads[1].affinity = 0;
        // Not ready, or the running thread ranks as high: no one to preempt
        scheduler.threads[1].suspend_count = 1;
        assert_eq!(scheduler.worker_masks::<WORKERS>(0).1, 0);
        scheduler.threads[1].suspend_count = 0;
        scheduler.threads[0].priority = 2;
        assert_eq!(scheduler.worker_masks::<WORKERS>(0).1, 0);
    }

    /// A wait satisfied while the waiter's registers are still out on a worker holds even if
    /// the signal is undone before they come back: Far Cry 3 sets its audio client's quit
    /// event (84) and clears it at once with a store; the thread must still see index 0
    #[test]
    fn a_signal_while_the_registers_are_out_is_not_lost_to_a_later_clear() {
        use crate::kernel::objects::{self, ObjectType};
        use crate::kernel::scheduler::{ThreadStatus, Wait, WaitKind};
        const QUIT: u32 = 0x2000;
        const WORK: u32 = 0x2100;
        let mut system = empty_system();
        system.memory.map(0x1000, 0x2000).unwrap();
        system.kernel.tls = crate::kernel::tls::Tls::new(Default::default());
        objects::initialize(
            &mut system.memory,
            QUIT,
            ObjectType::SynchronizationEvent,
            0,
        )
        .unwrap();
        objects::initialize(
            &mut system.memory,
            WORK,
            ObjectType::SynchronizationEvent,
            0,
        )
        .unwrap();
        let index = create_thread(
            &mut system.memory,
            &mut system.data,
            &mut system.kernel,
            4096,
            0x1000,
            &[],
            false,
        )
        .unwrap();
        let thread = &mut system.kernel.scheduler.threads[index];
        thread.status = ThreadStatus::Waiting(Wait {
            objects: vec![QUIT, WORK],
            kind: WaitKind::Any,
            deadline: None,
        });
        thread.running = true;
        // KeSetEvent(quit), the scheduler's check, then the title's store of 0
        objects::set_signal_state(&mut system.memory, QUIT, 1).unwrap();
        system.kernel.scheduler.wake(&mut system.memory, 0).unwrap();
        objects::set_signal_state(&mut system.memory, QUIT, 0).unwrap();
        // The result is final even before the worker gives the registers back.
        assert!(system.kernel.scheduler.contended.lock().unwrap().is_empty());
        let thread = &mut system.kernel.scheduler.threads[index];
        thread.running = false;
        thread.quantum_end_count = 1;
        assert!(!spinning_after_turn(
            thread,
            &system.memory,
            1,
            QUANTUM,
            true,
            false
        ));
        assert_eq!(thread.quantum_end_count, 0);
        thread.take_satisfied_wait();
        assert!(matches!(thread.status, ThreadStatus::Ready));
        assert_eq!(thread.state.gpr[3], u64::from(crate::hle::status::WAIT_0));
        // Nothing left over for a later wait
        assert_eq!(thread.satisfied_wait, None);
    }

    /// Alone in the Dark starts 35 threads; stacks no longer come from the 16 MiB system data
    /// Need for Speed: Most Wanted asks for small stacks and uses a little more: the thread
    /// gets the whole 64 KiB page its stack is reserved in, every byte of it mapped
    #[test]
    fn a_small_stack_gets_its_whole_page() {
        let mut system = empty_system();
        system.kernel.tls = crate::kernel::tls::Tls::new(Default::default());
        let index = create_thread(
            &mut system.memory,
            &mut system.data,
            &mut system.kernel,
            4096,
            0x1000,
            &[],
            false,
        )
        .unwrap();
        let block = system.kernel.scheduler.threads[index].block;
        assert_eq!(block.stack_base - block.stack_limit, 0x1_0000);
        assert!(system.memory.is_mapped(block.stack_limit));
        assert!(system.memory.is_mapped(block.stack_base - 4));
    }

    /// window, and an exited thread's stack goes back to the title's virtual memory
    #[test]
    fn many_large_stacks_fit_and_an_exited_threads_stack_is_released() {
        const STACK: u32 = 1 << 20;
        let mut system = empty_system();
        system.kernel.tls = crate::kernel::tls::Tls::new(Default::default());
        for _ in 0..48 {
            create_thread(
                &mut system.memory,
                &mut system.data,
                &mut system.kernel,
                STACK,
                0x1000,
                &[],
                false,
            )
            .unwrap();
        }
        let block = system.kernel.scheduler.threads[5].block;
        assert!(block.stack_base - block.stack_limit >= STACK);
        assert!(system.memory.is_mapped(block.stack_base - 4));
        assert!(system
            .kernel
            .virtual_memory
            .region_of(block.stack_limit)
            .is_some());
        let r1 = system.kernel.scheduler.threads[5].state.gpr[1] as u32;
        assert!((block.stack_limit..block.stack_base).contains(&r1));
        assert!(system.exit_thread(5, 0).is_none());
        assert!(!system.memory.is_mapped(block.stack_base - 4));
        assert!(system
            .kernel
            .virtual_memory
            .region_of(block.stack_limit)
            .is_none());
        // The thread object stays for its handles
        assert!(system.memory.is_mapped(block.kthread));
    }

    fn object_call(system: &mut System, name: &'static str, argument: u32) -> u32 {
        let mut state = (*system.main_thread().state).clone();
        let site = add_test_import(system, name);
        let out = system.data.allocate(&mut system.memory, 4).unwrap();
        state.gpr[3] = argument as u64;
        state.gpr[5] = out as u64;
        assert!(matches!(
            system.call_import(0, &mut state, site),
            AfterCall::Continue
        ));
        assert_eq!(state.gpr[3], 0);
        system.memory.read_u32(out).unwrap()
    }

    #[test]
    fn exited_thread_handles_keep_their_exit_status_across_allocations() {
        let mut system = three_threads();
        for (index, code) in [(1, 0), (2, 0xc000_0001)] {
            let thread = &system.kernel.scheduler.threads[index];
            let (handle, original) = (thread.handle, thread.block.kthread);
            assert!(system.exit_thread(index, code).is_none());
            // Other system allocations must not become part of the thread a
            // title inspects through ObReferenceObjectByHandle (UFC 3).
            let next = system.data.allocate(&mut system.memory, 0x200).unwrap();
            system.memory.write_bytes(next, &[0x55; 0x200]).unwrap();
            let exited = object_call(&mut system, "ObReferenceObjectByHandle", handle);
            for object in [exited, original] {
                assert_eq!(
                    objects::signal_state(&mut system.memory, object).unwrap(),
                    1
                );
                assert_eq!(system.memory.read_u32(object + 0x140).unwrap(), code);
            }
            assert_eq!(system.memory.read_u32(next + 0x130).unwrap(), 0x5555_5555);
        }
    }

    #[test]
    fn duplicated_handles_and_references_share_the_exited_thread_until_the_last_release() {
        let mut system = three_threads();
        let handle = system.kernel.scheduler.threads[1].handle;
        assert!(system.exit_thread(1, 7).is_none());
        let header = system.kernel.handles.object(handle).unwrap();
        let duplicate = system.kernel.handles.insert(header);
        let object = object_call(&mut system, "ObReferenceObjectByHandle", handle);
        assert_eq!(
            object_call(&mut system, "ObReferenceObjectByHandle", duplicate),
            object
        );
        object_call(&mut system, "NtClose", handle);
        object_call(&mut system, "NtClose", duplicate);
        object_call(&mut system, "ObDereferenceObject", object);
        assert!(system.kernel.thread_objects.referenced(object));
        assert_eq!(system.memory.read_u32(object + 0x140).unwrap(), 7);
        object_call(&mut system, "ObDereferenceObject", object);
        let handle = system.kernel.scheduler.threads[2].handle;
        assert!(system.exit_thread(2, 0).is_none());
        let reused = object_call(&mut system, "ObReferenceObjectByHandle", handle);
        assert_eq!(reused, object);
        assert_eq!(system.memory.read_u32(reused + 0x140).unwrap(), 0);
    }

    #[test]
    fn a_reference_obtained_before_exit_keeps_the_original_thread_alive() {
        let mut system = three_threads();
        let handle = system.kernel.scheduler.threads[1].handle;
        let object = object_call(&mut system, "ObReferenceObjectByHandle", handle);
        assert!(system.exit_thread(1, 11).is_none());
        assert_eq!(system.kernel.handles.object(handle), Some(object));
        object_call(&mut system, "NtClose", handle);
        assert!(system.kernel.thread_objects.referenced(object));
        assert_eq!(system.memory.read_u32(object + 0x140).unwrap(), 11);
        object_call(&mut system, "ObDereferenceObject", object);
        assert!(!system.kernel.thread_objects.referenced(object));
    }

    /// Thousands of short threads whose handles are never closed (Alone in the Dark): the handles
    /// move to signaled stand-ins and the blocks are reused, so the system data stays small
    #[test]
    fn short_threads_with_open_handles_reuse_their_blocks() {
        let mut system = empty_system();
        system.kernel.tls = crate::kernel::tls::Tls::new(Default::default());
        let spawn = |system: &mut System| {
            create_thread(
                &mut system.memory,
                &mut system.data,
                &mut system.kernel,
                0x10000,
                0x1000,
                &[],
                false,
            )
            .unwrap()
        };
        spawn(&mut system);
        let mut handles = Vec::new();
        for _ in 0..6000 {
            let index = spawn(&mut system);
            handles.push(system.kernel.scheduler.threads[index].handle);
            assert!(system.exit_thread(index, 0).is_none());
        }
        let kthreads: std::collections::BTreeSet<u32> = system
            .kernel
            .scheduler
            .threads
            .iter()
            .map(|thread| thread.block.kthread)
            .filter(|&kthread| kthread != 0)
            .collect();
        assert!(
            kthreads.len() < 64,
            "{} thread objects made",
            kthreads.len()
        );
        // Exited threads' records are taken too: the list scheduler passes walk stays short
        let records = system.kernel.scheduler.threads.len();
        assert!(records < 64, "{records} thread records");
        // Every open handle names a signaled stand-in
        for &handle in &handles[..10] {
            let object = system.kernel.handles.object(handle).unwrap();
            assert!(system.kernel.thread_objects.is_header(object));
            let signal = system
                .memory
                .read_u32(object + objects::header::SIGNAL_STATE)
                .unwrap();
            assert_eq!(signal, 1);
        }
        // A new thread's TLS slots start empty
        let index = spawn(&mut system);
        let tls = system.kernel.scheduler.threads[index].block.tls_data;
        let slot = crate::kernel::tls::Tls::slot_address(tls, 0);
        assert_eq!(system.memory.read_u32(slot).unwrap(), 0);
    }

    pub(super) fn add_test_import(system: &mut System, name: &'static str) -> u32 {
        let slot = system.imports.len();
        let site = 0x1000 + 4 * slot as u32;
        system.import_by_site.insert(site, slot);
        system.imports.push(ImportSlot {
            import: Import {
                library: "xboxkrnl.exe".into(),
                ordinal: 0,
                name: Some(name),
            },
            function: hle::find("xboxkrnl.exe", name),
            calls: 0,
        });
        site
    }

    #[test]
    fn pure_queries_still_execute_and_trace_without_requesting_a_wake() {
        let (mut system, mut state) = import_test_system();
        system.trace = import_trace::Trace::everything_for_test();
        let frequency = add_test_import(&mut system, "KeQueryPerformanceFrequency");
        assert!(matches!(
            system.call_import(0, &mut state, frequency),
            AfterCall::Continue
        ));
        assert_eq!(state.gpr[3], crate::kernel::time::TIME_BASE_FREQUENCY);
        assert!(!system.wake_pending);
        assert_eq!(system.imports[0].calls, 1);
        assert!(system
            .kernel
            .log
            .iter()
            .any(|line| line.contains("trace ") && line.contains("KeQueryPerformanceFrequency")));

        let protect = add_test_import(&mut system, "MmQueryAddressProtect");
        let address = system.data.allocate(&mut system.memory, 4).unwrap();
        state.gpr[3] = address as u64;
        assert!(matches!(
            system.call_import(0, &mut state, protect),
            AfterCall::Continue
        ));
        assert_eq!(state.gpr[3], 4); // PAGE_READWRITE
        assert!(!system.wake_pending);

        let get_tls = add_test_import(&mut system, "KeTlsGetValue");
        let slot = system.kernel.tls.allocate();
        let tls_data = system.kernel.scheduler.threads[0].block.tls_data;
        let tls_address = crate::kernel::tls::Tls::slot_address(tls_data, slot);
        for value in [17, 29] {
            system.memory.write_u32(tls_address, value).unwrap();
            state.gpr[3] = slot as u64;
            assert!(matches!(
                system.call_import(0, &mut state, get_tls),
                AfterCall::Continue
            ));
            assert_eq!(
                state.gpr[3], value as u64,
                "query must read the current value"
            );
            assert!(!system.wake_pending);
        }
    }

    /// KeInsertQueueDpc below DISPATCH_LEVEL runs the routine at once through the DPC
    /// trampoline, on the guest CPU: the routine sees DISPATCH_LEVEL and its four arguments,
    /// the caller gets TRUE back with its IRQL and stack restored
    #[test]
    fn a_dpc_queued_at_passive_level_runs_at_dispatch_level_and_returns_true() {
        use crate::kernel::layout::pcr;
        use frey_cpu::interpreter::Interpreter;

        let (mut system, mut state) = import_test_system();
        // The routine stores KPCR.CurrentIrql and r3-r6 at r31
        const ROUTINE: [u32; 7] = [
            0x894D_0018, // lbz r10,0x18(r13)
            0x915F_0000, // stw r10,0(r31)
            0x907F_0004, // stw r3,4(r31)
            0x909F_0008, // stw r4,8(r31)
            0x90BF_000C, // stw r5,12(r31)
            0x90DF_0010, // stw r6,16(r31)
            0x4E80_0020, // blr
        ];
        const CONTEXT: u32 = 0xC0FF_EE00;
        const ARGUMENTS: [u32; 2] = [0x1111_1111, 0x2222_2222];
        const RETURN: u32 = 0x0000_1F00;
        let routine = system
            .data
            .allocate_code(&mut system.memory, 4 * ROUTINE.len() as u32)
            .unwrap();
        for (index, word) in ROUTINE.iter().enumerate() {
            system
                .memory
                .write_u32(routine + 4 * index as u32, *word)
                .unwrap();
        }
        let dpc = system.data.allocate(&mut system.memory, 0x20).unwrap();
        let seen = system.data.allocate(&mut system.memory, 0x14).unwrap();
        system.memory.write_u32(dpc + 0x0C, routine).unwrap();
        system.memory.write_u32(dpc + 0x10, CONTEXT).unwrap();
        let irql = state.gpr[13] as u32 + pcr::CURRENT_IRQL;
        system.memory.write_u8(irql, 0).unwrap();
        let insert = add_test_import(&mut system, "KeInsertQueueDpc");
        let stack = state.gpr[1];
        state.gpr[31] = seen.into();
        state.lr = RETURN.into();
        state.gpr[3] = dpc.into();
        state.gpr[4] = ARGUMENTS[0].into();
        state.gpr[5] = ARGUMENTS[1].into();
        assert!(matches!(
            system.call_import(0, &mut state, insert),
            AfterCall::Continue
        ));
        let mut cpu = Interpreter::new();
        for _ in 0..100 {
            if state.pc == RETURN {
                break;
            }
            assert!(cpu.step(&mut state, &mut system.memory).is_none());
        }
        assert_eq!(state.pc, RETURN);
        assert_eq!(state.gpr[3], 1);
        assert_eq!(state.gpr[1], stack);
        assert_eq!(system.memory.read_u8(irql).unwrap(), 0);
        let seen: Vec<u32> = (0..5)
            .map(|index| system.memory.read_u32(seen + 4 * index).unwrap())
            .collect();
        assert_eq!(seen, [2, dpc, CONTEXT, ARGUMENTS[0], ARGUMENTS[1]]);
        // At DISPATCH_LEVEL the queuing stops with a reason
        system.memory.write_u8(irql, 2).unwrap();
        state.gpr[3] = dpc.into();
        assert!(!matches!(
            system.call_import(0, &mut state, insert),
            AfterCall::Continue
        ));
    }

    #[test]
    fn a_pulse_readies_the_waiters_and_leaves_the_event_reset() {
        use crate::kernel::scheduler::{Wait, WaitKind};

        let (mut system, mut state) = import_test_system();
        let waiter = create_thread(
            &mut system.memory,
            &mut system.data,
            &mut system.kernel,
            0x1000,
            0x2000,
            &[],
            false,
        )
        .unwrap();
        let event = system
            .data
            .allocate(&mut system.memory, objects::EVENT_SIZE)
            .unwrap();
        let previous = system.data.allocate(&mut system.memory, 4).unwrap();
        let handle = system.kernel.handles.insert(event);
        objects::initialize(&mut system.memory, event, ObjectType::NotificationEvent, 0).unwrap();
        system.kernel.scheduler.threads[waiter].status = ThreadStatus::Waiting(Wait {
            objects: vec![event],
            kind: WaitKind::Any,
            deadline: None,
        });
        let pulse = add_test_import(&mut system, "NtPulseEvent");
        state.gpr[3] = handle as u64;
        state.gpr[4] = previous as u64;
        assert!(matches!(
            system.call_import(0, &mut state, pulse),
            AfterCall::Continue
        ));
        assert_eq!(state.gpr[3], u64::from(crate::hle::status::SUCCESS));
        assert!(matches!(
            system.kernel.scheduler.threads[waiter].status,
            ThreadStatus::Ready
        ));
        assert_eq!(objects::signal_state(&mut system.memory, event).unwrap(), 0);
        assert_eq!(system.memory.read_u32(previous).unwrap(), 0);
        // Set before the pulse: reported, and reset after it
        objects::set_signal_state(&mut system.memory, event, 1).unwrap();
        state.gpr[3] = handle as u64;
        state.gpr[4] = previous as u64;
        system.call_import(0, &mut state, pulse);
        assert_eq!(system.memory.read_u32(previous).unwrap(), 1);
        assert_eq!(objects::signal_state(&mut system.memory, event).unwrap(), 0);
    }

    #[test]
    fn a_query_preserves_the_wake_requested_by_an_event_signal() {
        use crate::kernel::scheduler::{Wait, WaitKind};

        let (mut system, mut state) = import_test_system();
        let waiter = create_thread(
            &mut system.memory,
            &mut system.data,
            &mut system.kernel,
            0x1000,
            0x2000,
            &[],
            false,
        )
        .unwrap();
        let event = system
            .data
            .allocate(&mut system.memory, objects::EVENT_SIZE)
            .unwrap();
        let event_handle = system.kernel.handles.insert(event);
        let frequency = add_test_import(&mut system, "KeQueryPerformanceFrequency");
        for name in ["KeSetEvent", "NtSetEvent"] {
            objects::initialize(&mut system.memory, event, ObjectType::NotificationEvent, 0)
                .unwrap();
            system.kernel.scheduler.threads[waiter].status = ThreadStatus::Waiting(Wait {
                objects: vec![event],
                kind: WaitKind::Any,
                deadline: None,
            });
            system.wake_pending = false;
            let signal = add_test_import(&mut system, name);
            state.gpr[3] = if name == "KeSetEvent" {
                event
            } else {
                event_handle
            } as u64;
            state.gpr[4] = 0;
            assert!(matches!(
                system.call_import(0, &mut state, signal),
                AfterCall::Continue
            ));
            assert!(system.wake_pending, "{name} must request a scheduler check");
            assert!(matches!(
                system.call_import(0, &mut state, frequency),
                AfterCall::Continue
            ));
            assert!(
                system.wake_pending,
                "the following query must preserve that request"
            );
            system.kernel.scheduler.wake(&mut system.memory, 0).unwrap();
            assert!(matches!(
                system.kernel.scheduler.threads[waiter].status,
                ThreadStatus::Ready
            ));
        }
    }

    /// Guest threads entering one critical section, again while inside now and then, with
    /// quanta that end anywhere in the routines: every thread gets its turns (no wake is
    /// lost) and the section keeps them apart
    #[test]
    fn contended_critical_sections_lose_no_wake_and_no_exclusion() {
        use crate::enhancements::powerpc::{Block, Condition, CR0};
        use frey_cpu::memory::Memory;

        const THREADS: u32 = 4;
        const ROUNDS: u32 = 3_000;
        const SECTION: u32 = 0x3000;
        const COUNTER: u32 = 0x3040;
        const CODE: u32 = 0x4000;
        const THUNKS: [(u32, &str); 2] = [
            (0x3100, "RtlEnterCriticalSection"),
            (0x3110, "RtlLeaveCriticalSection"),
        ];
        for seed in 1..=8u64 {
            let mut system = empty_system();
            system.memory.map(0x3000, 0x2000).unwrap();
            system.kernel.tls = crate::kernel::tls::Tls::new(Default::default());
            hle::critical_section_initialize(&mut system.memory, SECTION, 0).unwrap();
            let routines = SectionRoutines::install(&mut system.memory, &mut system.data).unwrap();
            for (thunk, name) in THUNKS {
                let site = routines
                    .route_thunk(&mut system.memory, thunk, "xboxkrnl.exe", Some(name))
                    .unwrap()
                    .flatten()
                    .unwrap();
                add_test_import(&mut system, name);
                system.import_by_site.insert(site, system.imports.len() - 1);
            }
            let mut code = Block::default();
            code.load_immediate(31, ROUNDS);
            code.label("round");
            for (thunk, count) in [
                (THUNKS[0].0, false),
                (THUNKS[0].0, true),
                (THUNKS[1].0, true),
                (THUNKS[1].0, false),
            ] {
                code.load_immediate(3, SECTION);
                code.call(thunk);
                if count {
                    // Torn when two threads are inside at once
                    code.load_immediate(9, COUNTER);
                    code.lwz(8, 0, 9);
                    code.addi(8, 8, 1);
                    code.stw(8, 0, 9);
                }
            }
            code.addi(31, 31, -1);
            code.cmpwi(CR0, 31, 0);
            code.branch_if(Condition::NotEqual, CR0, "round");
            code.label("done");
            code.branch("done");
            for (index, word) in code.finish().into_iter().enumerate() {
                system
                    .memory
                    .write_u32(CODE + 4 * index as u32, word)
                    .unwrap();
            }
            for _ in 0..THREADS {
                create_thread(
                    &mut system.memory,
                    &mut system.data,
                    &mut system.kernel,
                    0x1000,
                    CODE,
                    &[],
                    false,
                )
                .unwrap();
            }
            let mut random = seed;
            let expected = 2 * THREADS * ROUNDS;
            let mut turns = 0;
            while system.memory.read_u32(COUNTER).unwrap() < expected {
                turns += 1;
                assert!(
                    turns < 4_000_000,
                    "seed {seed}: the threads stopped\n{}",
                    system.critical_section_waits().join("\n")
                );
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                if std::mem::take(&mut system.wake_pending) {
                    system.kernel.scheduler.wake(&mut system.memory, 0).unwrap();
                }
                // Any ready thread, not the next: priorities and wakes come in any order
                let ready: Vec<usize> = (0..THREADS as usize)
                    .filter(|&index| system.kernel.scheduler.threads[index].runnable())
                    .collect();
                assert!(
                    !ready.is_empty(),
                    "seed {seed}: every thread waits\n{}",
                    system.critical_section_waits().join("\n")
                );
                let index = ready[(random >> 32) as usize % ready.len()];
                let (_, stop) = system.run_thread(index, 1 + random % 60);
                assert!(stop.is_none(), "seed {seed}: {stop:?}");
            }
            for index in 0..THREADS as usize {
                let rounds = system.kernel.scheduler.threads[index].state.gpr[31];
                assert!(
                    rounds <= 1,
                    "seed {seed}: thread {index} has {rounds} rounds left"
                );
            }
        }
    }

    #[test]
    fn a_stopped_import_does_not_trace_a_later_internal_call() {
        let (mut system, mut state) = import_test_system();
        system.trace = import_trace::Trace::everything_for_test();
        let missing = add_test_import(&mut system, "UnimplementedForTraceTest");
        let internal = 0x3000;
        system.kernel.internal_calls.insert(
            internal,
            hle::find("xboxkrnl.exe", "KeGetCurrentProcessType").unwrap(),
        );
        assert!(matches!(
            system.call_import(0, &mut state, missing),
            AfterCall::Stop(Stop::UnimplementedImport { .. })
        ));
        assert!(system
            .kernel
            .log
            .iter()
            .any(|line| line.starts_with("trace ")));
        assert!(matches!(
            system.call_import(0, &mut state, internal),
            AfterCall::Continue
        ));
        assert!(!system
            .kernel
            .log
            .iter()
            .any(|line| line.starts_with("  ->")));
    }

    #[test]
    fn internal_and_unknown_calls_keep_the_conservative_wake() {
        let (mut system, mut state) = import_test_system();
        let site = 0x3000;
        system.kernel.internal_calls.insert(
            site,
            hle::find("xboxkrnl.exe", "KeGetCurrentProcessType").unwrap(),
        );
        assert!(matches!(
            system.call_import(0, &mut state, site),
            AfterCall::Continue
        ));
        assert!(system.wake_pending);
        system.wake_pending = false;
        assert!(matches!(
            system.call_import(0, &mut state, site + 4),
            AfterCall::Stop(_)
        ));
        assert!(system.wake_pending);
    }

    #[test]
    fn audit_deep_late_vblank_does_not_burst_next_turn() {
        let mut system = empty_system();
        let period = graphics::VBLANK_TICKS;
        system.kernel.graphics.interrupt_callback = Some((0x1000, 0));
        system.kernel.graphics.next_vblank = period;
        let late = 5 * period + 100;
        system.service_graphics(late).unwrap();
        assert_eq!(system.kernel.graphics.pending.len(), 1);
        eprintln!(
            "late vblank: now={late}, next={}",
            system.kernel.graphics.next_vblank
        );
        system.service_graphics(late + 1).unwrap();
        eprintln!(
            "100ns later: pending={}, next={}",
            system.kernel.graphics.pending.len(),
            system.kernel.graphics.next_vblank
        );
        assert_eq!(
            system.kernel.graphics.pending.len(),
            1,
            "Coalescing missed vblanks must advance to a future deadline"
        );
    }

    #[test]
    fn audit_deep_mftb_advances_within_single_thread_quantum() {
        let mut system = empty_system();
        system.kernel.tls = crate::kernel::tls::Tls::new(Default::default());
        let code_base = 0x8201_0000u32;
        system.memory.map(code_base, 0x1_0000).unwrap();
        let spr_268 = ((268u32 & 0x1F) << 16) | ((268u32 >> 5) << 11);
        let mftb_r3 = (31 << 26) | (3 << 21) | spr_268 | (371 << 1);
        let mftb_r4 = (31 << 26) | (4 << 21) | spr_268 | (371 << 1);
        let cmpld_r4_r3 = (31 << 26) | (1 << 21) | (4 << 16) | (3 << 11) | (32 << 1);
        let ble_loop = (16 << 26) | (4 << 21) | (1 << 16) | ((-8i32 as u32) & 0xFFFC);
        let blr = 0x4E80_0020u32;
        for (i, word) in [mftb_r3, mftb_r4, cmpld_r4_r3, ble_loop, blr]
            .into_iter()
            .enumerate()
        {
            system
                .memory
                .write_u32(code_base + (i as u32) * 4, word)
                .unwrap();
        }
        let index = create_thread(
            &mut system.memory,
            &mut system.data,
            &mut system.kernel,
            4096,
            code_base,
            &[],
            false,
        )
        .unwrap();
        system.kernel.scheduler.threads[index].state.lr = (code_base + 16) as u64;
        let (_ran, _stop) = system.run_thread(index, 200_000);
        let state = &system.kernel.scheduler.threads[index].state;
        assert!(
            state.gpr[4] > state.gpr[3],
            "guest thread must observe mftb advance inside one quantum: start={}, end={}",
            state.gpr[3],
            state.gpr[4],
        );
    }
}
