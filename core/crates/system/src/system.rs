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
use crate::kernel::input_poll::InputPoll;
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
#[cfg(test)]
mod input_tests;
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

/// Bytes kept free above the initial stack pointer (back chain and LR save area of the ABI)
pub const STACK_RESERVE: u32 = 0x100;
/// VSCR non-Java mode: Xenon vector code runs with denormals flushed
pub const VSCR_NON_JAVA: u32 = 1 << 16;
use crate::kernel::time::{NANOS_PER_TICK, TICKS_PER_MICROSECOND};
use crate::kernel::timers::TICKS_PER_MILLISECOND;

/// Why `run` returned.
#[derive(Debug)]
pub enum Stop {
    /// A renderer error invalidated pending GPU reads.
    RendererFailed(String),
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
    wake: wake::Wake,
    pub calls: u64,
    input_poll: Option<InputPoll>,
    paced_calls: u64,
    paced_ticks: u64,
}

impl ImportSlot {
    fn bind(import: Import) -> Self {
        Self {
            function: import
                .name
                .and_then(|name| hle::find(&import.library, name)),
            wake: wake::Wake::for_import(&import),
            input_poll: InputPoll::from_import(&import).filter(|_| InputPoll::enabled()),
            paced_calls: 0,
            paced_ticks: 0,
            import,
            calls: 0,
        }
    }
}

/// The actual reason for a scheduling boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum TurnEnd {
    #[default]
    Budget,
    Preempted,
    DelayZero,
    Yield,
    LockRetry,
    Handoff,
    Blocked,
    PendingLoad,
    Device,
    Stop,
}

impl TurnEnd {
    // Only explicit voluntary yields and spin-lock retries use the existing
    // interruptible backoff. A completed wait never inherits this penalty.
    fn backoff(self) -> bool {
        matches!(self, Self::DelayZero | Self::Yield | Self::LockRetry)
    }
    fn yielded(self) -> bool {
        self.backoff() || matches!(self, Self::Handoff | Self::Blocked | Self::Device)
    }

    fn record(self, stats: &mut crate::kernel::sync_stats::SyncStats, observed: bool) {
        stats.observed_turns += u64::from(observed);
        match self {
            Self::DelayZero => stats.zero_turns += 1,
            Self::Yield => stats.yield_turns += 1,
            Self::LockRetry => stats.retry_turns += 1,
            _ => {}
        }
    }
}

/// What happened to the running thread after an import call.
enum AfterCall {
    Continue,
    EndQuantum(TurnEnd),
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
    /// Spin hints by thread and PC (`FREY_HOT_FILE`). Workers use the PC at quantum end.
    pub yield_hints: frey_gpu::fast_hash::FastMap<(u32, u32), u64>,
    /// Kernel calls by import slot, thread and return address since `FREY_HOT_FROM`
    pub import_callers: frey_gpu::fast_hash::FastMap<(u32, u32, u32), u64>,
    pub samples: frey_gpu::fast_hash::FastMap<(u32, u32), u64>,
    /// Something may have satisfied a wait since the last check (a kernel call, an interrupt
    /// event): `Scheduler::wake` reads every waiting thread's objects, so it runs only then,
    /// at a deadline, or on a periodic check.
    wake_pending: bool,
    turn_end: TurnEnd,
    /// Guest FILETIME of the next check for unannounced changes to dispatcher
    /// objects. Only a full pass covers every object and the sign-in exchange.
    next_wait_check: u64,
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
    /// Last parallel device service in guest FILETIME, including early IRQs.
    last_housekeeping: u64,
    /// Report: the longest time between two housekeeping checks (100 ns ticks) and when (s);
    /// no check means no deadline is noticed
    pub housekeeping_gap: (u64, f32),
    housekeeping_seen: u64,
    /// Pad 0 as the host last set it, read while workers run (`run_for`)
    pub controls: Option<std::sync::Arc<crate::kernel::input::HostControls>>,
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

/// Exited threads' blocks waiting before one is taken again: a just-exited thread's object may
/// still be looked at by a thread that has not closed its handle yet
const SPARE_BLOCKS_KEPT: usize = 16;

/// The object can signal exit while a worker still holds the thread's registers.
/// Reuse the block and its scheduler slot together only after that worker returns.
fn take_spare_thread(kernel: &mut Kernel) -> Option<usize> {
    if kernel.spare_threads.len() <= SPARE_BLOCKS_KEPT {
        return None;
    }
    let position = kernel.spare_threads.iter().position(|&index| {
        let thread = &kernel.scheduler.threads[index];
        debug_assert!(matches!(thread.status, ThreadStatus::Exited(_)));
        !thread.running()
            && !kernel.thread_objects.referenced(thread.block.kthread)
            && !kernel.handles.has_object(thread.block.kthread)
            // Waits keep the original address even after handles move to a
            // signaled header. A WaitAll may still be waiting for another object.
            && !kernel.scheduler.has_waiters(thread.block.kthread)
    })?;
    kernel.spare_threads.remove(position)
}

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
    let stack_limit = kernel.virtual_memory.allocate_stack(memory, stack_size)?;
    let record = take_spare_thread(kernel);
    let spare = record.map(|index| kernel.scheduler.threads[index].block);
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
        nt_single_wait: false,
        wait_stats: None,
        backoff_until: 0,
        delay_probe: Default::default(),
        tick_wait: None,
        observe_resume: false,
        poll_until: 0,
        input_polls: Default::default(),
        recent_ends: std::env::var_os("FREY_STALL_DUMP").map(|_| Box::default()),
        quanta: record.map_or(0, |index| kernel.scheduler.threads[index].quanta + 1),
        deferred_peers: Default::default(),
        held_for: None,
        recent_end_count: 0,
        running_affinity: None,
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

pub(crate) fn profile_hints() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("FREY_HOT_FILE").is_some())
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

    /// Store open packages and retry pending profile files before the host
    /// collects the final log and report.
    pub fn flush_saves(&mut self) -> std::io::Result<()> {
        let content = &mut self.kernel.files.content;
        let result = content.flush_all();
        self.kernel.log.extend(content.take_problems());
        result.and(self.kernel.flush_profile_saves())
    }

    /// The executable the title asked to start in its place, once it stopped for it
    /// (XamLoaderLaunchTitle): read through the title's file system (a path without a device
    /// is on `game:`), with its launch data. None when the title asked for nothing; the reason
    /// when the executable cannot be read or the outgoing saves cannot be stored.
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
        Some(xex.and_then(|xex| {
            self.kernel
                .flush_profile_saves()
                .map_err(|error| format!("saving profile data before launching {path}: {error}"))?;
            let packages = self
                .kernel
                .files
                .content
                .keep()
                .map_err(|error| format!("saving packages before launching {path}: {error}"))?;
            Ok(Launch {
                xex,
                path,
                disc: self.kernel.files.disc(),
                launch_data: self.kernel.launch_data.take(),
                packages,
            })
        }))
    }

    /// Loads an executable a title started in its place (`take_launch`), its launch data set
    pub fn load_launch(launch: Launch, memory: GuestMemory) -> Result<Self, LoadError> {
        let mut system = Self::load_into(&launch.xex, launch.disc, memory)?;
        system.kernel.launch_data = launch.launch_data;
        system.kernel.files.content.adopt(launch.packages);
        Ok(system)
    }

    pub fn load(
        xex: &Xex,
        disc: Option<std::sync::Arc<dyn frey_formats::volume::Volume>>,
    ) -> Result<Self, LoadError> {
        Self::load_into(xex, disc, GuestMemory::new())
    }

    /// Load into fresh memory selected by the host before any guest threads start.
    pub fn load_into(
        xex: &Xex,
        disc: Option<std::sync::Arc<dyn frey_formats::volume::Volume>>,
        mut memory: GuestMemory,
    ) -> Result<Self, LoadError> {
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
        kernel
            .image_pages
            .register(executable, image.base, image.size);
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
            import_by_site.insert(site, imports.len());
            imports.push(ImportSlot::bind(import.clone()));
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
            turn_end: TurnEnd::Budget,
            next_wait_check: 0,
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

    /// Install the terminal error path before a renderer can own guest pages.
    pub fn attach_renderer(&mut self, mut renderer: Box<dyn frey_gpu::renderer::Renderer>) {
        renderer.on_failure(self.renderer_failure_handler());
        self.kernel.graphics.processor().renderer = Some(renderer);
    }

    /// Moves the command processor (with its renderer, installed by now) to its own thread
    /// (`gpu_thread`).
    pub fn start_gpu_thread(&mut self) {
        if self.kernel.graphics.gpu_thread.is_some() {
            return;
        }
        self.workers.register_gpu_host();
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
        self.run_serial(max_steps, None)
    }

    /// Guest writes to SignalState and host sign-in answers can bypass the
    /// kernel's signal path. Allow one TickCount period between full checks,
    /// regardless of the number of quanta, IRQs or targeted signals.
    fn checked_waits(&mut self, now: u64) {
        self.next_wait_check = now.saturating_add(TICKS_PER_MILLISECOND);
    }

    fn pick_serial(&mut self, now: u64) -> Result<Option<usize>, frey_cpu::memory::MemoryFault> {
        let due = [
            self.kernel.timers.earliest(),
            self.kernel.scheduler.earliest_deadline(),
        ]
        .into_iter()
        .flatten()
        .any(|deadline| deadline <= now);
        if !self.wake_pending && !due && now < self.next_wait_check {
            if let Some(index) = self.kernel.scheduler.next_runnable(now) {
                return Ok(Some(index));
            }
            // A guest store could have satisfied the last wait. Check once
            // before parking indefinitely or reporting a deadlock.
        }
        self.kernel.timers.fire(&mut self.memory, now)?;
        self.kernel.service_signin(&mut self.memory)?;
        self.kernel.scheduler.wake(&mut self.memory, now)?;
        self.wake_pending = false;
        self.checked_waits(now);
        Ok(self.kernel.scheduler.next_runnable(now))
    }

    fn run_serial(&mut self, max_steps: u64, limit: Option<Duration>) -> Stop {
        if self.kernel.clock.paused() {
            self.kernel.scheduler.issue = Default::default();
        }
        let end = limit.and_then(|time| std::time::Instant::now().checked_add(time));
        let mut steps = 0u64;
        // The thread of the previous turn and when that turn began (host ns)
        let mut previous: Option<(u32, u64, u64)> = None;
        let mut observer = poll::Observer::default();
        loop {
            if let Some(reason) = self.memory.gpu_failure() {
                return Stop::RendererFailed(reason.into());
            }
            if steps >= max_steps
                || end.is_some_and(|deadline| std::time::Instant::now() >= deadline)
            {
                return Stop::StepLimit;
            }
            self.kernel.clock.refresh();
            let graphics_began = self.kernel.clock.elapsed_nanos();
            if let Some((thread, began, instructions)) = previous.take() {
                let entry = self.thread_time.entry(thread).or_default();
                entry.0 += 1;
                entry.1 += instructions;
                entry.2 += self.kernel.clock.elapsed_nanos().saturating_sub(began);
            }
            let now = self.kernel.clock.system_time();
            // (With the GPU thread the processor runs there: nothing to time here)
            let pending = self.kernel.graphics.gpu_thread.is_none()
                && self.kernel.graphics.processor().has_work(&mut self.memory);
            if let Some(controls) = &self.controls {
                self.kernel.input.service(controls, now);
            }
            if let Err(fault) = self.memory.service_xma().and_then(|service| {
                self.wake_pending |= service.wake;
                self.service_graphics(now)
            }) {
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
            let now = self.kernel.clock.system_time();
            let candidate = match self.pick_serial(now) {
                Ok(candidate) => candidate,
                Err(fault) => {
                    return Stop::Cpu {
                        exit: Exit::MemoryFault(fault),
                        pc: 0,
                        thread: 0,
                    }
                }
            };
            let Some(index) = candidate else {
                // Nothing to run: sleep until the next event (a deadline, a timer, the vertical
                // blank) or until the GPU thread wakes this one (interrupts, finished packets)
                let remaining = end
                    .map(|deadline| deadline.saturating_duration_since(std::time::Instant::now()));
                match self.next_event_time() {
                    Some(deadline) => {
                        let wait = Duration::from_micros(
                            deadline.saturating_sub(now).div_ceil(TICKS_PER_MICROSECOND),
                        );
                        let wait = remaining.map_or(wait, |left| wait.min(left));
                        if !wait.is_zero() {
                            std::thread::park_timeout(wait);
                        }
                        continue;
                    }
                    None if self.kernel.graphics.gpu_thread.is_some() => {
                        match remaining {
                            Some(left) => std::thread::park_timeout(left),
                            None => std::thread::park(),
                        }
                        continue;
                    }
                    None => return Stop::Deadlock,
                }
            };
            let budget = quantum().min(max_steps - steps);
            let began = self.kernel.clock.elapsed_nanos();
            let thread_id = self.kernel.scheduler.threads[index].block.id;
            let processor = self.kernel.scheduler.threads[index].processor();
            let before = self.retired_instructions;
            self.kernel
                .scheduler
                .issue
                .begin(processor, &self.kernel.clock, now);
            self.kernel.scheduler.threads[index].dispatched();
            let (ran, stop, _) = self.run_observed(index, budget, &mut observer);
            self.kernel.scheduler.issue.finish(
                processor,
                &self.kernel.clock,
                self.retired_instructions - before,
            );
            self.log_traced_pcs(thread_id);
            let thread = &mut self.kernel.scheduler.threads[index];
            thread.backoff_until = if !self.kernel.clock.paused()
                && self.turn_end.backoff()
                && thread.runnable()
                && thread.poll_until == 0
            {
                self.kernel
                    .clock
                    .next_tick(self.kernel.clock.deadline_time())
            } else {
                0
            };
            if let Some(wait) = observer.pending.take() {
                if stop.is_none() && ran < max_steps - steps {
                    self.park_serial(&wait, end);
                }
            }
            previous = Some((thread_id, began, ran));
            steps += ran;
            if let Some(stop) = stop {
                return stop;
            }
        }
    }

    // A yield alone says nothing about whether the thread is making progress.
    // Only park for a closed path, never ahead of a ready peer or local GPU work.
    fn park_serial(&mut self, wait: &poll::TickWait, end: Option<std::time::Instant>) {
        if self.kernel.clock.paused()
            || self.wake_pending
            || self.kernel.scheduler.runnable_count() != 1
            || (self.kernel.graphics.gpu_thread.is_none()
                && self.kernel.graphics.processor().has_work(&mut self.memory))
        {
            return;
        }
        self.kernel.clock.refresh();
        let now = self.kernel.clock.system_time();
        let Some(left) = wait.remaining(self.kernel.clock.interrupt_time()) else {
            return;
        };
        let ticks = self
            .next_event_time()
            .unwrap_or(u64::MAX)
            .saturating_sub(now)
            .min(left);
        if ticks != 0 && wait.serial_ready(&self.memory) {
            let delay = Duration::from_nanos(ticks * NANOS_PER_TICK);
            std::thread::park_timeout(end.map_or(delay, |deadline| {
                delay.min(deadline.saturating_duration_since(std::time::Instant::now()))
            }));
        }
    }

    fn next_event_time(&self) -> Option<u64> {
        self.next_device_event()
            .into_iter()
            .chain(
                (self.kernel.profiles.prompt_open && !self.kernel.clock.paused())
                    .then_some(self.next_wait_check),
            )
            .chain(self.kernel.scheduler.earliest_deadline())
            .chain(
                self.kernel
                    .scheduler
                    .earliest_serial_ready(self.kernel.clock.system_time()),
            )
            .min()
    }

    /// A vertical blank can wake guest code only with an interrupt callback.
    fn next_device_event(&self) -> Option<u64> {
        let graphics = &self.kernel.graphics;
        [
            self.kernel.timers.earliest(),
            graphics.interrupt_callback.map(|_| graphics.next_vblank),
            self.controls
                .as_ref()
                .filter(|_| !self.kernel.clock.paused())
                .map(|_| self.kernel.input.next_service()),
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

    /// Serial dispatch checks waiters on the next pick.
    fn service_graphics(&mut self, now: u64) -> Result<(), frey_cpu::memory::MemoryFault> {
        self.wake_pending |= self.poll_graphics(now)?.is_some();
        Ok(())
    }

    /// Run the command processor, queue interrupts and return the event
    /// signalled for a parked dispatcher, if any.
    fn poll_graphics(&mut self, now: u64) -> Result<Option<u32>, frey_cpu::memory::MemoryFault> {
        self.refresh_time_stamp(now)?;
        let graphics = &mut self.kernel.graphics;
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
        if let Some(live) = self.live.as_mut() {
            let imports = self.imports.iter().map(|slot| (&slot.import, slot.calls));
            let guest_seconds = self.kernel.clock.elapsed_nanos() as f64 / 1e9;
            live.publish(frames, guest_seconds, imports);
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
        let due = graphics.interrupt_callback.is_some() && now >= graphics.next_vblank;
        // Sampling display_sync consumes a fractional tick. Advance it once per
        // blank, never for a scheduler sweep or MMIO read.
        let mut scanout = self
            .memory
            .scanout
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let period = if graphics.vblank_ticks != 0 {
            graphics.vblank_ticks
        } else if due {
            display_sync::vblank_period_ticks().unwrap_or(graphics::VBLANK_TICKS)
        } else {
            scanout.period()
        };
        scanout.sync(
            &self.kernel.clock,
            graphics.interrupt_callback.map(|_| graphics.next_vblank),
            period,
        );
        drop(scanout);
        if due {
            let processor = graphics.interrupt_processor;
            graphics
                .pending
                .push_back((graphics::SOURCE_VBLANK, processor));
            graphics.vblanks += 1;
            // Advance on the vblank grid in the same phase, coalescing missed vblanks after a
            // late turn into one interrupt. `FREY_VBLANK_HZ` (`vblank_ticks != 0`) overrides
            // display sync; otherwise use the panel's measured refresh (`display_sync`), else 60 Hz.
            let missed = (now - graphics.next_vblank) / period + 1;
            graphics.next_vblank += missed * period;
        }
        if graphics.interrupt_callback.is_some()
            && !graphics.pending.is_empty()
            && graphics.interrupt_event != 0
        {
            let held = self
                .kernel
                .scheduler
                .contended
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            // The private stub checks pending before subscribing, under the
            // same kernel lock. An active or migrating stub will drain the
            // queue itself. Re-signalling it would force an unrelated sweep.
            let event = graphics.interrupt_event;
            if held.waiters.contains(&event) && objects::signal_state(&mut self.memory, event)? == 0
            {
                objects::set_signal_state(&mut self.memory, event, 1)?;
                return Ok(Some(event));
            }
        }
        Ok(None)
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

    #[cfg(test)]
    fn run_thread(&mut self, index: usize, budget: u64) -> (u64, Option<Stop>, bool) {
        self.run_observed(index, budget, &mut poll::Observer::default())
    }

    fn fast_call_at(&self, site: u32) -> Option<fast_calls::FastCall> {
        let slot = *self.import_by_site.get(&site)?;
        self.imports[slot]
            .import
            .name
            .and_then(fast_calls::FastCall::by_name)
    }

    fn run_observed(
        &mut self,
        index: usize,
        budget: u64,
        observer: &mut poll::Observer,
    ) -> (u64, Option<Stop>, bool) {
        let block = self.kernel.scheduler.threads[index].block;
        observer.reset(
            [block.stack_limit, block.stack_base],
            self.kernel.variables.tick_count_address(),
        );
        let mut state = std::mem::take(&mut self.kernel.scheduler.threads[index].state);
        state.time_base = self.kernel.clock.time_base_anchor();
        let thread_id = self.kernel.scheduler.threads[index].block.id;
        crate::kernel::sync_stats::set_thread(thread_id);
        let before = state.retired_instructions;
        let mut stop = None;
        let mut steps = 0;
        self.turn_end = TurnEnd::Budget;
        let mut yielded = false;
        if self.kernel.scheduler.runnable_count() == 1 && !self.kernel.clock.paused() {
            if self.kernel.scheduler.threads[index].observe_resume {
                observer.begin_continuation(&state, &self.memory);
            } else {
                observer.begin_resume(&state, &self.memory, |site| self.fast_call_at(site));
            }
        }
        while steps < budget {
            let (ran, exit) = if observer.observing() {
                let retired = state.retired_instructions;
                let exit = observer.step(&mut state, &mut self.memory);
                (state.retired_instructions - retired, exit)
            } else {
                self.cpu.run(&mut state, &mut self.memory, budget - steps)
            };
            steps += ran;
            if observer.pending.is_some() && exit != Some(Exit::Yield) {
                break;
            }
            if exit.is_none() && ran != 0 && steps < budget {
                continue;
            }
            let Some(exit) = exit else {
                break;
            };
            if !exit.after_instruction() {
                steps += 1;
            }
            // The hint has retired. A real wait requires a stable observation.
            if exit == Exit::Yield {
                self.kernel.scheduler.sync_stats.spin_hints += 1;
                if profile_hints() {
                    *self.yield_hints.entry((thread_id, state.pc)).or_default() += 1;
                }
                if steps >= budget || observer.pending.is_some() {
                    yielded = true;
                    break;
                }
                if self.kernel.scheduler.runnable_count() == 1 && !self.kernel.clock.paused() {
                    observer.after_hint(&state, &self.memory);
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
            if let Exit::MemoryFault(fault) = exit {
                if self.resolve_user_fault(index, &mut state, fault) {
                    continue;
                }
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
            let arg = state.gpr[3] as u32;
            match self.call_import(index, &mut state, call_site) {
                AfterCall::Continue => {
                    let query = self
                        .fast_call_at(call_site)
                        .and_then(|call| call.query_exit(&self.memory, arg, state.gpr[3]));
                    if let Some(fast_calls::FastExit::Query(word)) = query {
                        observer.query(&state, &self.memory, word);
                        if observer.pending.is_some() {
                            break;
                        }
                    } else {
                        observer.cancel();
                    }
                }
                AfterCall::EndQuantum(
                    reason @ (TurnEnd::DelayZero | TurnEnd::Yield | TurnEnd::Handoff),
                ) => {
                    self.turn_end = reason;
                    yielded = true;
                    let name = self
                        .import_by_site
                        .get(&call_site)
                        .and_then(|&i| self.imports[i].import.name);
                    match name {
                        Some("NtYieldExecution") => observer.finish_call(&state, &self.memory, 0),
                        Some("KeDelayExecutionThread") if state.gpr[4] as u32 == 0 => {
                            observer.finish_call(&state, &self.memory, state.gpr[5] as u32)
                        }
                        _ => {}
                    }
                    break;
                }
                AfterCall::EndQuantum(reason) => {
                    self.turn_end = reason;
                    break;
                }
                AfterCall::Stop(reason) => {
                    stop = Some(reason);
                    break;
                }
            }
        }
        self.kernel.scheduler.threads[index].observe_resume = observer.pending.is_some()
            || (self.turn_end == TurnEnd::Budget && steps >= budget && stop.is_none());
        self.turn_end.record(
            &mut self.kernel.scheduler.sync_stats,
            observer.pending.is_some(),
        );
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
        (steps, stop, yielded)
    }

    /// Ends thread `index`: its object becomes signaled; the main thread ends the run.
    fn exit_thread(&mut self, index: usize, code: u32) -> Option<Stop> {
        self.wake_pending = true;
        let block = self.kernel.scheduler.threads[index].block;
        {
            let mut dispatcher = self
                .kernel
                .scheduler
                .contended
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Err(fault) = dispatcher.abandon_thread(&mut self.memory, block.kthread) {
                return Some(Stop::Cpu {
                    exit: Exit::MemoryFault(fault),
                    pc: 0,
                    thread: index as u32,
                });
            }
        }
        self.kernel.scheduler.threads[index].cancel_tick_wait();
        self.kernel.scheduler.ports.release(block.kthread);
        self.kernel.user_apcs.remove(&block.kthread);
        self.kernel.cancelled_tasks.remove(block.kthread);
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
            kernel.spare_threads.push_back(index);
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
        let started =
            self.kernel.clock.system_time() - self.kernel.clock.elapsed_nanos() / NANOS_PER_TICK;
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

    /// Cumulative counts at the same frame boundary as the CLI's heat
    /// sample. Report totals so a zero-frame interval loses no work.
    pub fn poll_sample(&self) -> Option<String> {
        profile_hints().then(|| {
            let stats = &self.kernel.scheduler.sync_stats;
            let [verified, other] = stats.hint_lines();
            let [idle, backoff, memory, fence, retry, stop] = stats.no_dispatch;
            format!(
                "poll totals: {} frames, {} spin hints, {} zero delays, {} lock retries\n\
                 {verified}\n{other}\n\
                 picks without dispatch: {idle} idle, {backoff} backoff, {memory} memory, \
                 {fence} fence ({} continued), {retry} retry, {stop} stop",
                self.kernel.graphics.frames(),
                stats.spin_hints,
                stats.zero_turns,
                stats.retry_turns,
                stats.fence_continuations
            )
        })
    }

    /// Cumulative counts at a CLI frame marker, after the workers have joined.
    /// No instruction tracing or extra guest reads. A repeated observation
    /// alone never proves that a guest turn was idle.
    pub fn repeat_profile(&self) -> Option<Vec<(String, u64)>> {
        use std::sync::atomic::Ordering::Relaxed;
        if !profile_hints() {
            return None;
        }
        let mut rows = self.kernel.scheduler.sync_stats.counters();
        let time = &self.worker_time;
        rows.extend([
            ("pick.dispatch".to_owned(), time.picks.load(Relaxed)),
            ("pick.no_dispatch".to_owned(), time.idle_picks.load(Relaxed)),
            (
                "lock.attempt".to_owned(),
                time.raised_spin_attempts.load(Relaxed),
            ),
            (
                "lock.retry".to_owned(),
                time.raised_spin_retries.load(Relaxed),
            ),
            (
                "audio.submitted".to_owned(),
                self.kernel.audio.frames_submitted,
            ),
        ]);
        for (&tid, &(turns, instructions, _)) in self.thread_time.iter() {
            rows.push((format!("guest.t{tid}.turns"), turns));
            rows.push((format!("guest.t{tid}.instructions"), instructions));
        }
        for (index, slot) in self.imports.iter().enumerate() {
            if slot.calls != 0 {
                let name = slot.import.display_name();
                rows.push((format!("call.{index}.{name}"), slot.calls));
            }
        }
        Some(rows)
    }

    /// Available for serial runs and fast-only worker runs too.
    pub fn sync_report(&self) -> Vec<String> {
        self.kernel
            .scheduler
            .sync_stats
            .report(self.kernel.graphics.frames())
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
        let attempts = time.raised_spin_attempts.load(Relaxed);
        for entry in self.imports.iter().filter(|entry| entry.paced_calls != 0) {
            lines.push(format!(
                "input pacing {}: {} deferred attempts, {:.1} ms requested wait (sum over threads)",
                entry.import.display_name(),
                entry.paced_calls,
                entry.paced_ticks as f64 / crate::kernel::timers::TICKS_PER_MILLISECOND as f64
            ));
        }
        if attempts != 0 {
            let retries = time.raised_spin_retries.load(Relaxed);
            lines.push(format!(
                "KeAcquireSpinLockAtRaisedIrql (workers, fast): {attempts} attempts, {retries} retries ({:.1}%)",
                100.0 * retries as f64 / attempts as f64
            ));
        }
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

    fn resolve_user_fault(
        &mut self,
        index: usize,
        state: &mut ThreadState,
        fault: frey_cpu::memory::MemoryFault,
    ) -> bool {
        let thread = self.kernel.scheduler.threads[index].block.kthread;
        if hle::xboxkrnl::user_mode::resolve_fault(&self.kernel, &mut self.memory, thread, fault) {
            return true;
        }
        let Some(entry) = self
            .kernel
            .user_entries
            .get_mut(&thread)
            .and_then(|entries| entries.last_mut())
            .filter(|entry| !entry.dispatching)
        else {
            return false;
        };
        entry
            .dispatch(
                &mut self.memory,
                state,
                self.kernel.user_dispatch_return,
                Some(fault),
            )
            .is_ok()
    }

    fn call_import(&mut self, index: usize, state: &mut ThreadState, call_site: u32) -> AfterCall {
        let thread_id = self.kernel.scheduler.threads[index].block.id;
        if !self.kernel.user_entries.is_empty() {
            let thread = self.kernel.scheduler.threads[index].block.kthread;
            if let Some(entry) = self
                .kernel
                .user_entries
                .get_mut(&thread)
                .and_then(|entries| entries.last_mut())
                .filter(|entry| !entry.dispatching)
            {
                return match entry.dispatch(
                    &mut self.memory,
                    state,
                    self.kernel.user_dispatch_return,
                    None,
                ) {
                    Ok(()) => AfterCall::Continue,
                    Err(fault) => AfterCall::Stop(Stop::Cpu {
                        exit: Exit::MemoryFault(fault),
                        pc: call_site,
                        thread: thread_id,
                    }),
                };
            }
        }
        if let Some(stub) = self.kernel.internal_calls.resolve(call_site) {
            use crate::kernel::InternalCall;
            let function = match stub {
                InternalCall::MayWake(function) => {
                    self.wake_pending = true;
                    function
                }
                InternalCall::Local(function) => function,
            };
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
        if let Some(rule) = self.imports[slot].input_poll {
            if let Some(now) = self.kernel.clock.live_system_time() {
                if self.pace_input(index, state, call_site, slot, rule, now) {
                    return AfterCall::EndQuantum(TurnEnd::Device);
                }
            }
        }
        let entry = &mut self.imports[slot];
        // Preserve a wake already requested by an earlier call.
        let signals_before = match entry.wake {
            wake::Wake::Never => None,
            wake::Wake::OnSignal => Some(objects::signals()),
            wake::Wake::Always => {
                self.wake_pending = true;
                None
            }
        };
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
        if signals_before.is_some_and(|before| before != objects::signals()) {
            self.wake_pending = true;
        }
        if !self.kernel.modules.new_thunks.is_empty() {
            self.bind_module_thunks();
        }
        after
    }

    /// Retry the SC with the original arguments. Only the admitted call may
    /// touch the guest buffer, submit a motor command or count as an import.
    fn pace_input(
        &mut self,
        index: usize,
        state: &mut ThreadState,
        site: u32,
        slot: usize,
        rule: InputPoll,
        now: u64,
    ) -> bool {
        let thread = &mut self.kernel.scheduler.threads[index];
        if let Some(deadline) = thread.input_polls.admit(rule, state.gpr[3] as u32, now) {
            // A guest at dispatch level must keep running. An unreadable PCR
            // cannot establish that it is safe to switch threads either.
            let irql = (state.gpr[13] as u32)
                .checked_add(crate::kernel::layout::pcr::CURRENT_IRQL)
                .and_then(|addr| self.memory.read_u8(addr).ok());
            if irql.is_some_and(|level| level < parallel::DISPATCH_LEVEL) {
                thread.poll_until = deadline;
                state.pc = site;
                let entry = &mut self.imports[slot];
                entry.paced_calls += 1;
                entry.paced_ticks += deadline - now;
                return true;
            }
        }
        if let Some(controls) = &self.controls {
            self.kernel.input.service(controls, now);
        }
        false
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
            self.import_by_site.insert(site, self.imports.len());
            self.imports.push(ImportSlot::bind(import));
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
        let name = slot.and_then(|s| self.imports[s].import.name);
        if name == Some("KeDelayExecutionThread") && outcome.is_ok() {
            self.kernel
                .scheduler
                .sync_stats
                .site(thread_id, state.lr as u32, 1);
        }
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
            Ok(Outcome::YieldZero) => {
                state.gpr[3] = crate::hle::status::SUCCESS as u64;
                AfterCall::EndQuantum(TurnEnd::DelayZero)
            }
            Ok(Outcome::Yield(value)) => {
                state.gpr[3] = value;
                AfterCall::EndQuantum(if name == Some("NtYieldExecution") {
                    TurnEnd::Yield
                } else {
                    TurnEnd::Handoff
                })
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
                AfterCall::EndQuantum(TurnEnd::LockRetry)
            }
            Ok(Outcome::Migrate) => {
                state.pc = call_site;
                AfterCall::EndQuantum(TurnEnd::Handoff)
            }
            Ok(Outcome::Wait(wait)) => {
                // Internal stubs can subscribe without first trying to acquire
                // the event. An already set signal must be checked even if the
                // serial scheduler has other runnable threads.
                if slot.is_none()
                    && !self.wake_pending
                    && wait.kind != crate::kernel::scheduler::WaitKind::Delay
                    && !wait.still_clear(&self.memory)
                {
                    self.wake_pending = true;
                }
                // The wrapper's caller too (wait wrappers are shared): its LR is saved at -8 of
                // the frame above (back chain at 0(r1))
                use frey_cpu::memory::Memory;
                let caller = self
                    .memory
                    .read_u32(state.gpr[1] as u32)
                    .and_then(|frame| self.memory.read_u32(frame.wrapping_sub(8)))
                    .unwrap_or(0);
                let since = (self.kernel.clock.deadline_time(), state.lr as u32, caller);
                let scheduler = &mut self.kernel.scheduler;
                debug_assert!(
                    wait.objects.is_empty() || {
                        let set = scheduler
                            .contended
                            .lock()
                            .unwrap_or_else(|p| p.into_inner());
                        wait.objects
                            .iter()
                            .all(|object| set.waiters.contains(object))
                    }
                );
                scheduler.park(index, wait);
                let thread = &mut scheduler.threads[index];
                self.wake_pending |= scheduler.ports.release(thread.block.kthread);
                thread.nt_single_wait = name == Some("NtWaitForSingleObjectEx");
                thread.waiting_since = Some(since);
                if let Some(stats) = &mut thread.wait_stats {
                    stats.begin();
                }
                AfterCall::EndQuantum(TurnEnd::Blocked)
            }
            Ok(Outcome::ExitThread(code)) => match self.exit_thread(index, code) {
                Some(stop) => AfterCall::Stop(stop),
                None => AfterCall::EndQuantum(TurnEnd::Blocked),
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
        // As for Content::drop, give unflushed writes one last chance if
        // the host skipped its final report or storage has recovered.
        let _ = self.kernel.flush_profile_saves();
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
            turn_end: TurnEnd::Budget,
            next_wait_check: 0,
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

    #[test]
    fn final_flush_reports_each_failed_save_and_retries_only_dirty_packages() {
        use crate::kernel::user_storage::Storage;
        use frey_formats::storage::ReadAt;

        const TITLE: u32 = 0x4D53_0842;
        let root = std::env::temp_dir().join(format!("frey-final-save-{}", std::process::id()));
        std::fs::write(&root, b"not a directory").unwrap();
        let mut system = empty_system();
        let storage = Storage::at(root.clone());
        let content = &mut system.kernel.files.content;
        content.storage = Some(storage.clone());
        content.title = TITLE;
        for name in ["first", "second"] {
            let volume = content.create(0, 1, name, vec![]);
            volume.create("slot", false).write_at(0, &[42]).unwrap();
        }
        assert!(content.mount("save", 0, 1, "first"));
        assert!(system.flush_saves().is_err());
        for name in ["first", "second"] {
            assert!(system
                .kernel
                .log
                .iter()
                .any(|line| line.contains(name) && line.contains("not stored")));
        }

        std::fs::remove_file(&root).unwrap();
        system.flush_saves().unwrap();
        let packages = storage.packages(0, TITLE);
        assert_eq!(packages.len(), 2);
        for package in packages {
            assert_eq!(package.files[0].1.read_vec(0, 1).unwrap(), [42]);
        }
        // Neither a second flush nor Drop should recreate unmodified packages.
        std::fs::remove_dir_all(&root).unwrap();
        system.flush_saves().unwrap();
        drop(system);
        assert!(!root.exists());
    }

    #[test]
    fn dropping_a_session_retries_a_failed_profile_write() {
        use crate::kernel::user_storage::{SettingValue, Storage};
        let mut system = empty_system();
        let root = std::env::temp_dir().join(format!("frey-drop-profile-{}", std::process::id()));
        let storage = Storage::at(root.clone());
        system.kernel.user_storage = Some(storage.clone());
        std::fs::write(&root, b"offline").unwrap();
        let value = SettingValue {
            data_type: 0,
            bytes: vec![42; 8],
        };
        assert!(system
            .kernel
            .store_profile_settings(1, 1, vec![(5, value.clone())])
            .is_err());
        std::fs::remove_file(&root).unwrap();
        drop(system);
        assert_eq!(storage.settings(1, 1).unwrap()[&5], value);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn final_flush_retries_unstored_profile_data_without_replacing_unreadable_files() {
        use crate::kernel::achievements::Achievement;
        use crate::kernel::user_storage::{SettingValue, Storage};

        let (mut system, mut state) = import_test_system();
        let profile = crate::kernel::profiles::Profile::local("Frey");
        let owner = profile.xuid;
        let root = std::env::temp_dir().join(format!("frey-final-profile-{}", std::process::id()));
        let storage = Storage::at(root.clone());
        let old = SettingValue {
            data_type: 0,
            bytes: vec![42; 8],
        };
        storage
            .save_settings(owner, 1, &[(1, old.clone())].into())
            .unwrap();
        storage
            .save_achievements(owner, 1, &[(7, 100), (8, 200)].into())
            .unwrap();
        system.image.title_id = 1;
        system.kernel.profiles.set_user(0, Some(profile));
        system.kernel.user_storage = Some(storage.clone());
        system.kernel.achievements.defined = Some(std::sync::Arc::new(vec![
            Achievement {
                id: 8,
                ..Default::default()
            },
            Achievement {
                id: 9,
                ..Default::default()
            },
        ]));

        // The first load fails as well. On recovery we must merge with the files
        // that were already there, preserving the original time of achievement 8.
        let offline = root.with_extension("offline");
        std::fs::rename(&root, &offline).unwrap();
        std::fs::write(&root, b"not a directory").unwrap();
        let setting = 0x4000_0000u32;
        let block = setting + 64;
        system.memory.map(setting, 0x1000).unwrap();
        system.memory.write_u32(setting + 16, 2).unwrap();
        system.memory.write_u64(setting + 32, 6).unwrap();
        system.memory.write_u32(block, 2).unwrap();
        system.memory.write_u32(block + 4, block + 8).unwrap();
        system.memory.write_u32(block + 12, 8).unwrap();
        system.memory.write_u32(block + 20, 9).unwrap();
        for (name, args) in [
            ("XamUserWriteProfileSettings", [1, 0, 1, setting, 0]),
            ("XMsgStartIORequest", [0xFB, 0xB_0008, 0, block, 8]),
        ] {
            for (reg, arg) in state.gpr[3..].iter_mut().zip(args) {
                *reg = arg.into();
            }
            let result = hle::find("xam.xex", name).unwrap()(&mut Call {
                state: &mut state,
                memory: &mut system.memory,
                data: &mut system.data,
                kernel: &mut system.kernel,
                image: &system.image,
            });
            assert!(matches!(result, Ok(Outcome::Return(_))));
        }
        assert!(system.flush_saves().is_err());
        std::fs::remove_file(&root).unwrap();
        std::fs::rename(offline, &root).unwrap();
        system.flush_saves().unwrap();
        let settings = storage.settings(owner, 1).unwrap();
        assert_eq!(settings[&1], old);
        assert_eq!(settings[&2].bytes, 6u64.to_be_bytes());
        let earned = storage.achievements(owner, 1).unwrap();
        assert_eq!(earned[&7], 100);
        assert_eq!(earned[&8], 200);
        assert!(earned.contains_key(&9));
        std::fs::remove_dir_all(&root).unwrap();
        system.flush_saves().unwrap();
        drop(system);
        assert!(!root.exists());
    }

    #[test]
    fn relaunch_preserves_dirty_packages_through_write_and_load_failures() {
        use crate::kernel::user_storage::Storage;
        use frey_formats::storage::ReadAt;
        use frey_formats::xex::constants::{MAGIC, OPTIONAL_HEADERS};

        const PATH: &str = r"save:\next.xex";
        const TITLE: u32 = 0x4D53_0842;
        let root = std::env::temp_dir().join(format!("frey-launch-save-{}", std::process::id()));
        std::fs::write(&root, b"not a directory").unwrap();
        let mut system = empty_system();
        let storage = Storage::at(root.clone());
        let content = &mut system.kernel.files.content;
        content.storage = Some(storage.clone());
        content.title = TITLE;
        let package = content.create(0, 1, "installer", vec![]);
        assert!(content.mount("save", 0, 1, "installer"));
        // A readable XEX header with no image. The error comes after handoff.
        let mut header = [0u8; OPTIONAL_HEADERS];
        header[..MAGIC.len()].copy_from_slice(MAGIC);
        package
            .create("next.xex", false)
            .write_at(0, &header)
            .unwrap();
        system.kernel.launch_data = Some(vec![42]);
        system.kernel.launch_request = Some(PATH.into());
        let error = system.take_launch().unwrap().err().expect("save must fail");
        assert!(error.contains("saving packages"), "{error}");
        assert_eq!(system.kernel.launch_data.as_deref(), Some(&[42][..]));
        assert!(system
            .kernel
            .files
            .content
            .package(0, 1, "installer")
            .is_some());

        // An unsaved profile also blocks handoff, leaving the same package
        // available to the outgoing title.
        system.kernel.user_storage = Some(storage.clone());
        let setting = crate::kernel::user_storage::SettingValue {
            data_type: 0,
            bytes: vec![42; 8],
        };
        assert!(system
            .kernel
            .store_profile_settings(1, TITLE, vec![(5, setting.clone())])
            .is_err());
        system.kernel.launch_request = Some(PATH.into());
        let error = system.take_launch().unwrap().err().expect("save must fail");
        assert!(error.contains("saving profile data"), "{error}");
        assert_eq!(system.kernel.launch_data.as_deref(), Some(&[42][..]));

        std::fs::remove_file(&root).unwrap();
        system.kernel.launch_request = Some(PATH.into());
        let launch = system.take_launch().unwrap().unwrap();
        assert_eq!(launch.launch_data.as_deref(), Some(&[42][..]));
        assert_eq!(storage.settings(1, TITLE).unwrap()[&5], setting);
        drop(system); // The CLI releases the original system before the new load.
        assert!(System::load_launch(launch, GuestMemory::new()).is_err());
        let packages = storage.packages(0, TITLE);
        assert_eq!(packages.len(), 1);
        let (path, file) = &packages[0].files[0];
        assert_eq!(path, "next.xex");
        assert_eq!(file.read_vec(0, header.len()).unwrap(), header);
        std::fs::remove_dir_all(root).unwrap();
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

    #[test]
    fn serial_checks_follow_elapsed_guest_time_and_pending_wakes() {
        let (mut system, _) = import_test_system();
        let start = system.kernel.clock.system_time();
        assert_eq!(system.pick_serial(start).unwrap(), Some(0));
        let next = start + TICKS_PER_MILLISECOND;
        for _ in 0..TICKS_PER_MILLISECOND {
            assert_eq!(system.pick_serial(next - 1).unwrap(), Some(0));
        }
        assert_eq!(system.next_wait_check, next);
        assert_eq!(system.pick_serial(next).unwrap(), Some(0));
        assert_eq!(system.next_wait_check, next + TICKS_PER_MILLISECOND);
        system.wake_pending = true;
        assert_eq!(system.pick_serial(next + 1).unwrap(), Some(0));
        assert!(!system.wake_pending);
        assert_eq!(system.next_wait_check, next + 1 + TICKS_PER_MILLISECOND);
    }

    #[test]
    fn serial_checks_direct_signals_before_parking() {
        let (mut system, _) = import_test_system();
        let now = system.kernel.clock.system_time();
        let event = system
            .data
            .allocate(&mut system.memory, objects::EVENT_SIZE)
            .unwrap();
        objects::initialize(&mut system.memory, event, ObjectType::NotificationEvent, 0).unwrap();
        let scheduler = &mut system.kernel.scheduler;
        scheduler.park(0, scheduler.wait_for_signal(event));
        assert_eq!(system.pick_serial(now).unwrap(), None);
        assert_eq!(system.next_event_time(), None);
        system.kernel.profiles.prompt_open = true;
        assert_eq!(system.next_event_time(), Some(now + TICKS_PER_MILLISECOND));
        system.kernel.profiles.prompt_open = false;
        objects::set_signal_state(&mut system.memory, event, 1).unwrap();
        assert_eq!(system.pick_serial(now).unwrap(), Some(0));
    }

    #[test]
    fn controller_deadlines_follow_the_live_host_and_guest_clock() {
        use crate::kernel::{input::HostControls, timers::TICKS_PER_MILLISECOND};
        let mut system = empty_system();
        let now = system.kernel.clock.system_time();
        let host = std::sync::Arc::new(HostControls::default());
        assert!(system.next_device_event().is_none());
        system.controls = Some(host.clone());
        assert_eq!(system.next_device_event(), Some(0));
        system.kernel.input.service(&host, now);
        assert_eq!(
            system.next_device_event(),
            Some(now + 4 * TICKS_PER_MILLISECOND)
        );
        system
            .kernel
            .input
            .service(&host, now + 5 * TICKS_PER_MILLISECOND);
        assert_eq!(
            system.next_device_event(),
            Some(now + 8 * TICKS_PER_MILLISECOND)
        );
        system.kernel.clock.pause();
        assert!(system.next_device_event().is_none());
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

    #[test]
    fn a_worker_slices_for_a_higher_priority_peer_only_on_its_processor() {
        const WORKERS: usize = 6;
        let mut system = three_threads();
        let scheduler = &mut system.kernel.scheduler;
        scheduler.threads[0].priority = 1;
        scheduler.threads[1].priority = 2;
        let pick = |scheduler: &crate::kernel::scheduler::Scheduler| {
            scheduler.pick_for(0, 0, WORKERS, &mut 0)
        };
        assert_eq!(pick(scheduler), Some((1, false)));
        scheduler.threads[1].backoff_until = 10;
        assert_eq!(pick(scheduler), Some((0, true)));
        scheduler.threads[1].suspend_count = 1;
        assert_eq!(pick(scheduler), Some((0, true)));
        scheduler.threads[1].affinity = 1 << 3;
        assert_eq!(pick(scheduler), Some((0, false)));
        scheduler.threads[1].affinity = 0;
        scheduler.threads[1].status = crate::kernel::scheduler::ThreadStatus::Exited(0);
        assert_eq!(pick(scheduler), Some((0, false)));
    }

    /// A ready thread asks for its processor's worker only when the thread running there has
    /// a lower priority; that thread is the one run in slices
    #[test]
    fn a_ready_thread_preempts_only_a_running_thread_of_a_lower_priority() {
        const WORKERS: usize = 6;
        let mut system = three_threads();
        let scheduler = &mut system.kernel.scheduler;
        scheduler.threads[0].start_on_worker();
        assert_eq!(
            scheduler.worker_masks::<WORKERS>(0, |_, _, _| false).1,
            0,
            "equal priorities"
        );
        assert!(!scheduler.outranked(0, WORKERS));
        scheduler.threads[1].priority = 2;
        assert_eq!(scheduler.worker_masks::<WORKERS>(0, |_, _, _| false).1, 1);
        assert!(scheduler.outranked(0, WORKERS));
        assert!(!scheduler.outranked(1, WORKERS));
        // On another processor it preempts no one there
        scheduler.threads[1].affinity = 1 << 3;
        assert_eq!(scheduler.worker_masks::<WORKERS>(0, |_, _, _| false).1, 0);
        assert!(!scheduler.outranked(0, WORKERS));
        scheduler.threads[1].affinity = 0;
        // Not ready, or the running thread ranks as high: no one to preempt
        scheduler.threads[1].suspend_count = 1;
        assert_eq!(scheduler.worker_masks::<WORKERS>(0, |_, _, _| false).1, 0);
        scheduler.threads[1].suspend_count = 0;
        scheduler.threads[0].priority = 2;
        assert_eq!(scheduler.worker_masks::<WORKERS>(0, |_, _, _| false).1, 0);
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
        let wait = Wait {
            objects: vec![QUIT, WORK],
            kind: WaitKind::Any,
            deadline: None,
        };
        let scheduler = &mut system.kernel.scheduler;
        assert_eq!(
            scheduler
                .evaluate_marking(
                    &mut system.memory,
                    &wait,
                    scheduler.threads[index].block.kthread,
                    0
                )
                .unwrap(),
            None
        );
        scheduler.park(index, wait);
        scheduler.threads[index].start_on_worker();
        // KeSetEvent(quit), the scheduler's check, then the title's store of 0
        objects::set_signal_state(&mut system.memory, QUIT, 1).unwrap();
        system.kernel.scheduler.wake(&mut system.memory, 0).unwrap();
        objects::set_signal_state(&mut system.memory, QUIT, 0).unwrap();
        // The result is final even before the worker gives the registers back.
        assert!(system
            .kernel
            .scheduler
            .contended
            .lock()
            .unwrap()
            .waiters
            .is_empty());
        let thread = &mut system.kernel.scheduler.threads[index];
        thread.running_affinity = None;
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

    fn queue_user_apc(system: &mut System, handle: u32) -> u32 {
        let mut state = (*system.main_thread().state).clone();
        let site = add_test_import(system, "NtQueueApcThread");
        state.gpr[3] = handle.into();
        state.gpr[4] = 0x2000;
        assert!(matches!(
            system.call_import(0, &mut state, site),
            AfterCall::Continue
        ));
        state.gpr[3] as u32
    }

    fn mutant_call(system: &mut System, index: usize, name: &'static str, args: &[u32]) -> u32 {
        let site = add_test_import(system, name);
        let mut state = (*system.kernel.scheduler.threads[index].state).clone();
        for (reg, arg) in state.gpr[3..].iter_mut().zip(args) {
            *reg = u64::from(*arg);
        }
        assert!(matches!(
            system.call_import(index, &mut state, site),
            AfterCall::Continue
        ));
        state.gpr[3] as u32
    }

    fn create_owned_mutant(system: &mut System, owner: usize) -> u32 {
        let out = system.data.allocate(&mut system.memory, 4).unwrap();
        assert_eq!(
            mutant_call(system, owner, "NtCreateMutant", &[out, 0, 1]),
            0
        );
        system.memory.read_u32(out).unwrap()
    }

    #[test]
    fn ke_release_mutant_can_abandon_all_recursion_levels() {
        let mut system = three_threads();
        let handle = create_owned_mutant(&mut system, 1);
        let mutant = system.kernel.handles.object(handle).unwrap();
        let wait = [mutant, 0, 0, 0, 0];
        assert_eq!(
            mutant_call(&mut system, 1, "KeWaitForSingleObject", &wait),
            0
        );
        // KeReleaseMutant returns the previous count, NtReleaseMutant an NTSTATUS.
        assert_eq!(
            mutant_call(&mut system, 1, "KeReleaseMutant", &[mutant, 0, 1, 0]) as i32,
            -1
        );
        assert_eq!(
            mutant_call(&mut system, 2, "KeWaitForSingleObject", &wait),
            hle::status::ABANDONED_WAIT_0
        );
        assert_eq!(
            mutant_call(&mut system, 2, "NtReleaseMutant", &[handle, 0]),
            hle::status::SUCCESS
        );
        let thread_handle = system.main_thread().handle;
        assert_eq!(
            mutant_call(&mut system, 2, "NtReleaseMutant", &[thread_handle, 0]),
            hle::status::OBJECT_TYPE_MISMATCH
        );
    }

    #[test]
    fn an_exiting_owner_wakes_a_mutant_waiter_even_after_the_handle_closed() {
        let mut system = three_threads();
        let handle = create_owned_mutant(&mut system, 1);
        let object = system.kernel.handles.object(handle).unwrap();
        let wait = add_test_import(&mut system, "NtWaitForSingleObjectEx");
        let mut state = (*system.main_thread().state).clone();
        state.gpr[3..=6].copy_from_slice(&[handle.into(), 0, 0, 0]);
        assert!(matches!(
            system.call_import(0, &mut state, wait),
            AfterCall::EndQuantum(_)
        ));
        object_call(&mut system, "NtClose", handle);
        assert!(system.exit_thread(1, 0).is_none());
        system.kernel.scheduler.wake(&mut system.memory, 0).unwrap();
        let thread = system.main_thread();
        assert_eq!(
            thread.state.gpr[3],
            u64::from(hle::status::ABANDONED_WAIT_0)
        );
        let owner = thread.block.kthread;
        assert_eq!(
            system
                .memory
                .read_u32(object + objects::MUTANT_OWNER)
                .unwrap(),
            owner
        );
        assert_eq!(
            objects::signal_state(&mut system.memory, object).unwrap(),
            0
        );
    }

    #[test]
    fn a_reused_thread_block_does_not_own_the_previous_threads_mutant() {
        let mut system = three_threads();
        let original = system.kernel.scheduler.threads[1].block.kthread;
        let handle = create_owned_mutant(&mut system, 1);
        assert!(system.exit_thread(1, 0).is_none());
        for _ in 0..SPARE_BLOCKS_KEPT {
            let index = spawn_test_thread(&mut system);
            assert!(system.exit_thread(index, 0).is_none());
        }
        let index = spawn_test_thread(&mut system);
        let thread = &system.kernel.scheduler.threads[index];
        assert_eq!(thread.block.kthread, original);
        assert_eq!(
            mutant_call(&mut system, index, "NtReleaseMutant", &[handle, 0]),
            hle::status::MUTANT_NOT_OWNED
        );
    }

    #[test]
    fn cancellation_does_not_follow_a_reused_thread_block() {
        let mut system = three_threads();
        let original = system.kernel.scheduler.threads[1].block.kthread;
        system.kernel.cancelled_tasks.insert(original);
        assert!(system.exit_thread(1, 0).is_none());
        for _ in 0..SPARE_BLOCKS_KEPT {
            let index = spawn_test_thread(&mut system);
            assert!(system.exit_thread(index, 0).is_none());
        }
        let index = spawn_test_thread(&mut system);
        let thread = system.kernel.scheduler.threads[index].block.kthread;
        assert_eq!(thread, original);
        assert!(!system.kernel.cancelled_tasks.contains(&thread));
    }

    #[test]
    fn user_apcs_do_not_follow_a_reused_thread_block() {
        let mut system = three_threads();
        let thread = &system.kernel.scheduler.threads[1];
        let (handle, original) = (thread.handle, thread.block.kthread);
        assert_eq!(queue_user_apc(&mut system, handle), hle::status::SUCCESS);
        assert_eq!(system.kernel.user_apcs[&original].len(), 1);
        assert!(system.exit_thread(1, 0).is_none());

        for _ in 0..SPARE_BLOCKS_KEPT {
            let index = spawn_test_thread(&mut system);
            assert!(system.exit_thread(index, 0).is_none());
        }
        let index = spawn_test_thread(&mut system);
        let thread = &system.kernel.scheduler.threads[index];
        assert_eq!(thread.block.kthread, original);
        let mut state = (*thread.state).clone();
        let delay = add_test_import(&mut system, "KeDelayExecutionThread");
        state.gpr[4] = 1; // Alertable zero delay must yield instead of entering an APC.
        assert!(matches!(
            system.call_import(index, &mut state, delay),
            AfterCall::EndQuantum(TurnEnd::DelayZero)
        ));
        assert!(!system.kernel.user_apcs.contains_key(&original));
    }

    #[test]
    fn user_apcs_cannot_be_queued_to_a_referenced_exited_thread() {
        let mut system = three_threads();
        let handle = system.kernel.scheduler.threads[1].handle;
        let object = object_call(&mut system, "ObReferenceObjectByHandle", handle);
        assert!(system.exit_thread(1, 0).is_none());
        assert_eq!(system.kernel.handles.object(handle), Some(object));
        assert_eq!(
            queue_user_apc(&mut system, handle),
            hle::status::INVALID_HANDLE
        );
        assert!(!system.kernel.user_apcs.contains_key(&object));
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

    fn spawn_test_thread(s: &mut System) -> usize {
        create_thread(
            &mut s.memory,
            &mut s.data,
            &mut s.kernel,
            4096,
            0x1000,
            &[],
            false,
        )
        .unwrap()
    }

    #[test]
    fn wait_all_keeps_the_original_thread_signal_until_the_last_exit() {
        let mut system = three_threads();
        let list = system.data.allocate(&mut system.memory, 8).unwrap();
        for index in [1, 2] {
            let handle = system.kernel.scheduler.threads[index].handle;
            system
                .memory
                .write_u32(list + 4 * (index as u32 - 1), handle)
                .unwrap();
        }
        let mut state = (*system.main_thread().state).clone();
        let site = add_test_import(&mut system, "NtWaitForMultipleObjectsEx");
        // WaitAll on two thread handles, no timeout.
        state.gpr[3..=8].copy_from_slice(&[2, u64::from(list), 0, 0, 0, 0]);
        assert!(matches!(
            system.call_import(0, &mut state, site),
            AfterCall::EndQuantum(_)
        ));
        assert!(system.exit_thread(1, 0).is_none());
        system.kernel.scheduler.wake(&mut system.memory, 0).unwrap();
        assert!(matches!(
            system.main_thread().status,
            ThreadStatus::Waiting(_)
        ));

        // Run past the spare pool and leave a replacement thread alive.
        for _ in 0..SPARE_BLOCKS_KEPT {
            let next = spawn_test_thread(&mut system);
            assert!(system.exit_thread(next, 0).is_none());
        }
        let replacement = spawn_test_thread(&mut system);
        assert!(system.exit_thread(2, 0).is_none());
        system.kernel.scheduler.wake(&mut system.memory, 0).unwrap();
        assert!(matches!(system.main_thread().status, ThreadStatus::Ready));
        assert_eq!(system.main_thread().state.gpr[3], 0);
        assert_ne!(replacement, 1);
        assert_eq!(spawn_test_thread(&mut system), 1);
    }

    #[test]
    fn an_exited_thread_keeps_its_record_until_the_worker_returns() {
        let mut system = three_threads();
        let first = 1;
        let original = system.kernel.scheduler.threads[first].block;
        system.kernel.scheduler.threads[first].start_on_worker();
        system.kernel.scheduler.threads[2].held_for = Some(crate::kernel::scheduler::WakeHold {
            waker: first,
            quanta: 0,
            until: 100,
        });
        assert!(system.kernel.scheduler.held(2, 0));
        assert!(system.exit_thread(first, 0).is_none());
        for _ in 0..SPARE_BLOCKS_KEPT {
            let next = spawn_test_thread(&mut system);
            assert!(system.exit_thread(next, 0).is_none());
        }
        let next = spawn_test_thread(&mut system);
        assert_ne!(next, first);
        assert_ne!(
            system.kernel.scheduler.threads[next].block.kthread,
            original.kthread
        );
        assert!(system.exit_thread(next, 0).is_none());
        let exited = &mut system.kernel.scheduler.threads[first];
        exited.return_from_worker(&mut system.memory).unwrap();
        exited.quanta += 1;
        assert!(!system.kernel.scheduler.held(2, 0));
        let reused = spawn_test_thread(&mut system);
        assert_eq!(reused, first);
        assert!(!system.kernel.scheduler.held(2, 0));
        let block = system.kernel.scheduler.threads[reused].block;
        assert_eq!(block.kthread, original.kthread);
        assert_ne!(block.id, original.id);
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

    #[test]
    fn delay_uses_call_time_and_only_zero_enters_yield_backoff() {
        let (mut system, mut state) = import_test_system();
        let site = add_test_import(&mut system, "KeDelayExecutionThread");
        let p = 0x2000;
        system.memory.map(p, 8).unwrap();
        state.gpr[4] = 0;
        state.gpr[5] = 0;
        assert!(matches!(
            system.call_import(0, &mut state, site),
            AfterCall::EndQuantum(TurnEnd::DelayZero)
        ));
        state.gpr[5] = p as u64;
        system.memory.write_u64(p, 0).unwrap();
        assert!(matches!(
            system.call_import(0, &mut state, site),
            AfterCall::EndQuantum(TurnEnd::DelayZero)
        ));
        system.memory.write_u64(p, 1).unwrap();
        assert!(matches!(
            system.call_import(0, &mut state, site),
            AfterCall::EndQuantum(TurnEnd::Handoff)
        ));
        const DELAY: u64 = 100 * TICKS_PER_MICROSECOND;
        system.memory.write_u64(p, DELAY.wrapping_neg()).unwrap();
        let cached = system.kernel.clock.system_time();
        // A deadline based on the cached time would already have expired.
        system.kernel.clock.advance_filetime(DELAY + 1);
        let before = system.kernel.clock.deadline_time();
        assert_eq!(system.kernel.clock.system_time(), cached);
        assert!(before > cached + DELAY);
        assert!(matches!(
            system.call_import(0, &mut state, site),
            AfterCall::EndQuantum(TurnEnd::Blocked)
        ));
        let after = system.kernel.clock.deadline_time();
        let s = &mut system.kernel.scheduler;
        let deadline = s.earliest_deadline().unwrap();
        assert!((before..=after).contains(&(deadline - DELAY)));
        assert_eq!(s.sync_stats.delay, [1, 1, 0, 0, 1, 0, 0, 1, 0]);
        s.wake(&mut system.memory, deadline - 1).unwrap();
        assert!(!s.threads[0].runnable());
        s.wake(&mut system.memory, deadline).unwrap();
        assert!(s.threads[0].runnable());
        assert_eq!(s.threads[0].state.gpr[3], 0);
        assert!(!TurnEnd::Blocked.backoff());
        assert!(!TurnEnd::Handoff.backoff());
    }

    #[test]
    fn wait_statistics_separate_poll_signal_and_timeout_without_double_counting() {
        let (mut system, mut state) = import_test_system();
        let site = add_test_import(&mut system, "NtWaitForSingleObjectEx");
        let clear = add_test_import(&mut system, "NtClearEvent");
        let event = system
            .data
            .allocate(&mut system.memory, objects::EVENT_SIZE)
            .unwrap();
        let handle = system.kernel.handles.insert(event);
        objects::initialize(
            &mut system.memory,
            event,
            ObjectType::SynchronizationEvent,
            1,
        )
        .unwrap();
        system.memory.map(0x2000, 8).unwrap();
        system.memory.write_u64(0x2000, 0).unwrap();
        let mut wait = |system: &mut System, p: u64| {
            state.gpr[3..7].copy_from_slice(&[handle as u64, 0, 0, p]);
            system.call_import(0, &mut state, site)
        };
        assert!(matches!(wait(&mut system, 0x2000), AfterCall::Continue));
        assert_eq!(objects::signal_state(&mut system.memory, event).unwrap(), 0);
        assert!(matches!(wait(&mut system, 0x2000), AfterCall::Continue));
        assert!(matches!(
            wait(&mut system, 0),
            AfterCall::EndQuantum(TurnEnd::Blocked)
        ));
        assert_eq!(system.kernel.scheduler.earliest_deadline(), None);
        system.kernel.scheduler.threads[0].start_on_worker();
        objects::set_signal_state(&mut system.memory, event, 1).unwrap();
        for _ in 0..2 {
            system.kernel.scheduler.wake(&mut system.memory, 0).unwrap();
        }
        let t = &mut system.kernel.scheduler.threads[0];
        t.running_affinity = None;
        t.take_satisfied_wait();
        system.memory.write_u64(0x2000, (-20i64) as u64).unwrap();
        assert!(matches!(
            wait(&mut system, 0x2000),
            AfterCall::EndQuantum(TurnEnd::Blocked)
        ));
        let s = &mut system.kernel.scheduler;
        let end = s.earliest_deadline().unwrap();
        s.wake(&mut system.memory, end).unwrap();
        assert_eq!(
            s.threads[0].state.gpr[3],
            crate::hle::status::TIMEOUT as u64
        );
        assert_eq!(s.sync_stats.nt, [1, 1, 0, 2, 0, 0]);
        assert_eq!((s.sync_stats.signalled, s.sync_stats.expired), (1, 1));
        system.wake_pending = false;
        state.gpr[3] = handle as u64;
        assert!(matches!(
            system.call_import(0, &mut state, clear),
            AfterCall::Continue
        ));
        assert!(!system.wake_pending);
    }

    pub(super) fn add_test_import(system: &mut System, name: &'static str) -> u32 {
        let slot = system.imports.len();
        let site = 0x1000 + 4 * slot as u32;
        system.import_by_site.insert(site, slot);
        system.imports.push(ImportSlot::bind(Import {
            library: "xboxkrnl.exe".into(),
            ordinal: 0,
            name: Some(name),
        }));
        site
    }

    #[test]
    fn late_module_bindings_use_the_same_wake_rules_as_the_title() {
        let (mut system, mut state) = import_test_system();
        for (i, (library, name)) in [
            ("xboxkrnl.exe", "KeEnableFpuExceptions"),
            ("xboxkrnl.exe", "VdRetrainEDRAM"),
            ("xboxkrnl.exe", "VdGetSystemCommandBuffer"),
            ("xam.xex", "NetDll_XNetGetEthernetLinkStatus"),
            ("xam.xex", "NetDll_XNetGetBroadcastVersionStatus"),
        ]
        .into_iter()
        .enumerate()
        {
            let site = 0x1000 + 4 * i as u32;
            system.kernel.modules.new_thunks.push((
                site,
                Import {
                    library: library.into(),
                    name: Some(name),
                    ordinal: 0,
                },
            ));
            system.bind_module_thunks();
            state.gpr[3..=4].fill(0);
            assert!(matches!(
                system.call_import(0, &mut state, site),
                AfterCall::Continue
            ));
            assert_eq!(state.gpr[3], 0, "{name}");
            assert!(!system.wake_pending, "{name}");
        }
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
        let scheduler = &mut system.kernel.scheduler;
        scheduler.park(waiter, scheduler.wait_for_signal(event));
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
            let scheduler = &mut system.kernel.scheduler;
            scheduler.park(waiter, scheduler.wait_for_signal(event));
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
                let (_, stop, _) = system.run_thread(index, 1 + random % 60);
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
    fn audio_frame_waits_and_live_clients_skip_sweeps_but_client_exit_wakes_waiters() {
        use frey_cpu::memory::Memory;
        let (mut system, mut state) = import_test_system();
        let register = add_test_import(&mut system, "XAudioRegisterRenderDriverClient");
        let unregister = add_test_import(&mut system, "XAudioUnregisterRenderDriverClient");
        let callback = system.data.allocate(&mut system.memory, 8).unwrap();
        let driver = system.data.allocate(&mut system.memory, 4).unwrap();
        state.gpr[3] = callback.into();
        state.gpr[4] = driver.into();
        assert!(matches!(
            system.call_import(0, &mut state, register),
            AfterCall::Continue
        ));
        let stub = system.kernel.audio.render_stub;
        let check = stub + 4; // second sc of the audio render stub
        let mut client = (*system.kernel.scheduler.threads[1].state).clone();
        system.wake_pending = false;
        assert!(matches!(
            system.call_import(1, &mut client, stub),
            AfterCall::EndQuantum(TurnEnd::Blocked)
        ));
        assert!(!system.wake_pending);
        let due = system.kernel.scheduler.earliest_deadline().unwrap();
        system.pick_serial(due).unwrap();
        assert!(system.kernel.scheduler.threads[1].runnable());
        for pending in [false, true] {
            system.wake_pending = pending;
            assert!(matches!(
                system.call_import(1, &mut client, check),
                AfterCall::Continue
            ));
            assert_eq!(system.wake_pending, pending);
        }
        state.gpr[3] = system.memory.read_u32(driver).unwrap().into();
        assert!(matches!(
            system.call_import(0, &mut state, unregister),
            AfterCall::Continue
        ));
        let scheduler = &mut system.kernel.scheduler;
        let object = scheduler.threads[1].block.kthread;
        scheduler.park(0, scheduler.wait_for_signal(object));
        system.wake_pending = false;
        assert!(matches!(
            system.call_import(1, &mut client, check),
            AfterCall::EndQuantum(TurnEnd::Blocked)
        ));
        assert!(system.wake_pending);
        assert_eq!(system.pick_serial(due).unwrap(), Some(0));
    }

    #[test]
    fn parking_in_a_local_stub_still_releases_an_io_completion_slot() {
        use crate::kernel::io_completion::{Outputs, Packet};
        use crate::kernel::scheduler::Wait;

        let (mut system, mut state) = import_test_system();
        let port = system
            .data
            .allocate(&mut system.memory, objects::EVENT_SIZE)
            .unwrap();
        let io_status = system.data.allocate(&mut system.memory, 8).unwrap();
        let owner = system.kernel.scheduler.threads[0].block.kthread;
        let ports = &mut system.kernel.scheduler.ports;
        ports.create(port, 1);
        ports
            .post(
                &mut system.memory,
                port,
                Packet {
                    key: 0,
                    context: 0,
                    status: 0,
                    information: 0,
                },
            )
            .unwrap();
        let out = Outputs {
            key: 0,
            context: 0,
            io_status,
        };
        assert_eq!(
            ports.remove(&mut system.memory, port, owner, out).unwrap(),
            Some(0)
        );
        let site = 0x3000;
        system
            .kernel
            .internal_calls
            .insert_local(site, |_| Ok(hle::Outcome::Wait(Wait::delay(1))));
        system.wake_pending = false;
        assert!(matches!(
            system.call_import(0, &mut state, site),
            AfterCall::EndQuantum(TurnEnd::Blocked)
        ));
        assert!(system.wake_pending);
        assert!(!system.kernel.scheduler.ports.release(owner));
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
        let (_ran, _stop, _) = system.run_thread(index, 200_000);
        let state = &system.kernel.scheduler.threads[index].state;
        assert!(
            state.gpr[4] > state.gpr[3],
            "guest thread must observe mftb advance inside one quantum: start={}, end={}",
            state.gpr[3],
            state.gpr[4],
        );
    }

    #[test]
    fn retry_is_not_a_voluntary_yield() {
        use frey_cpu::memory::Memory;
        let (mut system, _) = import_test_system();
        let site = add_test_import(&mut system, "KfAcquireSpinLock");
        system.memory.map(site, 4096).unwrap();
        system.memory.write_u32(site, crate::loader::SC).unwrap();
        system.memory.write_u32(0xa000_3000, 0x9900_1000).unwrap();
        system.kernel.scheduler.threads[0].state.gpr[3] = 0xa000_3000;
        let (_, stop, yielded) = system.run_thread(0, 100);
        assert!(stop.is_none());
        assert_eq!(system.kernel.scheduler.threads[0].state.pc, site);
        assert!(!yielded);
    }

    #[test]
    fn serial_yield_wait_requires_an_unchanged_path() {
        use frey_cpu::memory::Memory;
        for work in [true, false] {
            let (mut system, _) = import_test_system();
            let site = add_test_import(&mut system, "NtYieldExecution");
            system.memory.map(site, 4096).unwrap();
            system.memory.write_u32(site, crate::loader::SC).unwrap();
            if work {
                system.memory.write_u32(site + 4, 0x38e7_0001).unwrap(); // addi r7,r7,1
                system.memory.write_u32(site + 8, 0x4bff_fff8).unwrap();
            } else {
                system.memory.write_u32(site + 4, 0x4bff_fffc).unwrap();
            }
            let mut observer = poll::Observer::default();
            for turn in 0..3 {
                let (_, stop, yielded) = system.run_observed(0, 100, &mut observer);
                assert!(stop.is_none() && yielded);
                assert_eq!(observer.pending.is_some(), !work && turn > 0);
            }
        }
    }

    /// The scheduler distinguishes a yielding call from a retry, a block and ordinary work.
    #[test]
    fn yield_signal_marks_voluntary_yields_not_work_or_blocks() {
        use crate::kernel::scheduler::ThreadStatus;
        use frey_cpu::memory::Memory;

        // A yielding call leaves the thread ready: a voluntary yield.
        let (mut system, _) = import_test_system();
        let site = add_test_import(&mut system, "NtYieldExecution");
        system.memory.map(site, 4096).unwrap();
        system.memory.write_u32(site, crate::loader::SC).unwrap();
        system.kernel.scheduler.threads[0].state.pc = site;
        let (_, stop, yielded) = system.run_thread(0, 10_000);
        assert!(stop.is_none());
        assert!(yielded, "NtYieldExecution while ready is a voluntary yield");
        assert!(matches!(
            system.kernel.scheduler.threads[0].status,
            ThreadStatus::Ready
        ));

        // A full turn of real work exhausts the budget without yielding.
        let (mut system, _) = import_test_system();
        let code = 0x2000;
        system.memory.map(code, 4096).unwrap();
        system.memory.write_u32(code, 0x3863_0001).unwrap(); // addi r3,r3,1
        system.memory.write_u32(code + 4, 0x4bff_fffc).unwrap(); // b -4
        system.kernel.scheduler.threads[0].state.pc = code;
        let (_, stop, yielded) = system.run_thread(0, 100);
        assert!(stop.is_none());
        assert!(!yielded, "a turn of work is not a yield");

        // A blocking wait ends the quantum but parks the thread: not a voluntary yield.
        let (mut system, _) = import_test_system();
        let site = add_test_import(&mut system, "KeDelayExecutionThread");
        system.memory.map(site, 4096).unwrap();
        system.memory.write_u32(site, crate::loader::SC).unwrap();
        let interval = 0x3000;
        system.memory.map(interval, 4096).unwrap();
        system
            .memory
            .write_u64(interval, (-10_000_000i64) as u64)
            .unwrap(); // -1 s relative
        let state = &mut system.kernel.scheduler.threads[0].state;
        state.pc = site;
        state.gpr[3] = 0; // mode
        state.gpr[4] = 0; // alertable
        state.gpr[5] = interval.into();
        let (_, stop, yielded) = system.run_thread(0, 10_000);
        assert!(stop.is_none());
        assert!(!yielded, "a blocking wait is not a voluntary yield");
        assert!(matches!(
            system.kernel.scheduler.threads[0].status,
            ThreadStatus::Waiting(_)
        ));
    }
}
