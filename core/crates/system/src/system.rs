//! One running title: memory, kernel state and the guest threads, run by the scheduler.

use std::time::Duration;

use frey_cpu::interpreter::{Exit, Interpreter};
use frey_cpu::jit::Jit;
use frey_cpu::memory::Memory;
use frey_cpu::state::ThreadState;
use frey_formats::xex::Xex;

use crate::hle::{self, Call, Failure, Outcome};
use crate::kernel::objects::{self, ObjectType};
use crate::kernel::scheduler::{GuestThread, ThreadStatus};
use crate::kernel::thread_block::ThreadBlock;
use crate::kernel::{graphics, Kernel};
use crate::loader::{self, Import, LoadError, LoadedImage, BLR, SC};
use crate::memory::GuestMemory;
use crate::system_data::SystemData;

pub(crate) mod fast_calls;
mod journal;
pub mod parallel;

/// Instructions a thread runs before the scheduler moves on
const QUANTUM: u64 = 10_000;

/// The single-threaded quantum: `QUANTUM`, or for debugging env `FREY_QUANTUM=<n>` (small
/// quanta interleave threads almost anywhere, as hardware threads running at once do)
fn quantum() -> u64 {
    static VALUE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("FREY_QUANTUM").ok().and_then(|text| text.parse().ok()).unwrap_or(QUANTUM)
    })
}
/// `twi 31,r0,20`: the debug-print service trap
const DEBUG_PRINT_TRAP: u32 = 0x0FE0_0014;
/// Debug prints noted, then dropped
const DEBUG_PRINTS_NOTED: usize = 64;

/// Instructions of the quantum a thread-priority hint (`or r31,r31,r31`) uses up
const YIELD_HINT_COST: u64 = 512;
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
    /// The main thread returned or exited
    Exited(u32),
    /// Every thread waits and nothing can wake them
    Deadlock,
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
    pub samples: std::collections::HashMap<
        (u32, u32),
        u64,
        std::hash::BuildHasherDefault<crate::address_map::AddressHasher>,
    >,
    /// Something may have satisfied a wait since the last check (a kernel call, an interrupt
    /// event): `Scheduler::wake` reads every waiting thread's objects, so it runs only then,
    /// at a deadline, or every `WAKE_CHECK_TURNS` turns
    wake_pending: bool,
    turns: u64,
    /// The last turn ended in a yield (`run_thread`)
    yielded: bool,
    /// Debugging: an import whose calls are logged with their arguments (env `FREY_TRACE_IMPORT`)
    trace_import: Option<String>,
    /// Per thread id: quanta run, instructions, host nanoseconds of its scheduler turns (the
    /// quantum plus the scheduler work around it) — where wall time goes
    pub thread_time: crate::address_map::AddressMap<(u64, u64, u64)>,
    /// Host nanoseconds in the command processor and renderer (when they had work)
    pub graphics_nanos: u64,
    /// With `FREY_TRACE_IMPORT=*`: tracing of every import starts once a file whose name
    /// contains this text is opened (env `FREY_TRACE_AFTER`; empty: from the start)
    trace_after: Option<String>,
    /// Imports left out of `*` tracing (env `FREY_TRACE_SKIP`, comma-separated names): the
    /// frequent ones that would use up the trace limit
    trace_skip: Vec<String>,
    /// Debug-print traps seen (`debug_print`)
    debug_prints: usize,
    /// Calls traced so far in `*` mode
    traced: u64,
    /// The call being made is traced: its result is logged too
    tracing_call: bool,
    /// Where host threads running guest code spent their time (`parallel`)
    pub worker_time: parallel::WorkerTime,
    /// When workers last serviced graphics and checked waits (`parallel`)
    last_housekeeping: u64,
    /// The workers' event rings, kept across runs (`journal`)
    journal: Vec<journal::Ring>,
    /// The live view's server, when started (`start_live`)
    pub live: Option<crate::live::Live>,
}

/// Presented frame times kept for reports
const PRESENT_LOG_LIMIT: usize = 1 << 20;

/// Calls logged per traced import
const TRACE_LIMIT: u64 = 100_000;

/// `FREY_WATCH_OBJECT=<hex pc>,<hex offset>,<hex length>[,<hex register>]`
fn watch_object() -> Option<(u32, u32, u32, u32)> {
    static SPEC: std::sync::OnceLock<Option<(u32, u32, u32, u32)>> = std::sync::OnceLock::new();
    *SPEC.get_or_init(|| {
        let text = std::env::var("FREY_WATCH_OBJECT").ok()?;
        let mut parts = text.split(',').map(|part| u32::from_str_radix(part.trim(), 16).ok());
        // A fourth field: the register (hex), r3 without it
        Some((parts.next()??, parts.next()??, parts.next()??, parts.next().flatten().unwrap_or(3)))
    })
}

/// The trace limit: `FREY_TRACE_LIMIT` or [`TRACE_LIMIT`]
/// Words printed at each register of a traced instruction (`FREY_TRACE_WORDS`, default 1)
fn traced_words() -> u32 {
    static WORDS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *WORDS.get_or_init(|| std::env::var("FREY_TRACE_WORDS").ok().and_then(|text| text.parse().ok()).unwrap_or(1))
}

fn trace_limit() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("FREY_TRACE_LIMIT")
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(TRACE_LIMIT)
    })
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
    let stack_size = if stack_size == 0 {
        kernel.default_stack_size
    } else {
        stack_size
    };
    let layout = kernel.tls.layout;
    let block = ThreadBlock::create(memory, data, stack_size, id, pc, &layout)?;
    objects::initialize(memory, block.kthread, ObjectType::Thread, 0)?;
    if kernel.title_process == 0 {
        use crate::kernel::layout::process;
        kernel.title_process = data.allocate(memory, process::SIZE)?;
        memory.write_u32(kernel.title_process + process::THREAD_QUANTUM, process::DEFAULT_THREAD_QUANTUM)?;
    }
    memory.write_u32(block.kthread + crate::kernel::layout::thread::PROCESS, kernel.title_process)?;
    let mut state = ThreadState {
        pc,
        lr: kernel.thread_exit_stub as u64,
        vscr: VSCR_NON_JAVA,
        ..ThreadState::default()
    };
    state.gpr[1] = (block.stack_base - STACK_RESERVE) as u64;
    state.gpr[13] = block.pcr as u64;
    for (index, value) in arguments.iter().enumerate() {
        state.gpr[3 + index] = *value;
    }
    let handle = kernel.handles.insert(block.kthread);
    Ok(kernel.scheduler.spawn(GuestThread {
        block,
        handle,
        state,
        status: ThreadStatus::Ready,
        suspend_count: suspended as u32,
        priority: 0,
        affinity: 0,
        waiting_since: None,
        backoff_until: 0,
        quantum_ends: [0; crate::kernel::scheduler::SPIN_WINDOW],
        quantum_end_count: 0,
        running: false,
    }))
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
    pub fn load(
        xex: &Xex,
        disc: Option<std::sync::Arc<dyn frey_formats::volume::Volume>>,
    ) -> Result<Self, LoadError> {
        let mut memory = GuestMemory::new();
        crate::kernel::video::initialize_display_registers(&mut memory.gpu_registers);
        let mut data = SystemData::default();
        let image = loader::load(xex, &mut memory, &mut data)?;

        let exit_stub = data.allocate_code(&mut memory, 8)?;
        memory.write_u32(exit_stub, SC)?;
        memory.write_u32(exit_stub + 4, BLR)?;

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
        kernel.variables = crate::kernel::variables::initialize(&image, &mut memory)?;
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
        Ok(Self {
            memory,
            data,
            image,
            kernel,
            cpu: Jit::new(),
            imports,
            import_by_site,
            retired_instructions: 0,
            trace_import: std::env::var("FREY_TRACE_IMPORT").ok(),
            thread_time: Default::default(),
            graphics_nanos: 0,
            trace_after: std::env::var("FREY_TRACE_AFTER").ok().filter(|text| !text.is_empty()),
            debug_prints: 0,
            trace_skip: std::env::var("FREY_TRACE_SKIP")
                .map(|text| text.split(',').map(str::to_string).collect())
                .unwrap_or_default(),
            traced: 0,
            tracing_call: false,
            worker_time: Default::default(),
            last_housekeeping: 0,
            journal: Vec::new(),
            live: None,
            samples: Default::default(),
            wake_pending: true,
            turns: 0,
            yielded: false,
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
        let thread = crate::gpu_thread::GpuThread::start(self.kernel.graphics.processor.clone(), view);
        self.memory.gpu_kick = thread.thread();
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
                let deadlines = [
                    self.kernel.scheduler.earliest_deadline(),
                    self.kernel.timers.earliest(),
                    self.kernel
                        .graphics
                        .interrupt_callback
                        .map(|_| self.kernel.graphics.next_vblank),
                ];
                match deadlines.into_iter().flatten().min() {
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
                    let events = [
                        self.kernel.scheduler.earliest_deadline(),
                        self.kernel.timers.earliest(),
                        self.kernel
                            .graphics
                            .interrupt_callback
                            .map(|_| self.kernel.graphics.next_vblank),
                    ];
                    let nearest = events.into_iter().flatten().min().unwrap_or(u64::MAX);
                    // At most IDLE_WAIT_LIMIT: Sleep(0) alone does not prove the thread only
                    // waits (it may count or work between yields); with no event at all the
                    // wait had no end but the GPU thread's next wake-up
                    let wait = Duration::from_micros(
                        nearest.saturating_sub(now) / TICKS_PER_MICROSECOND,
                    )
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
            let (ran, stop) = self.run_thread(index, budget);
            self.log_traced_pcs(thread_id);
            // A yield after (almost) no work: a spin loop (Sleep(0), spin hints); or full
            // quanta that keep ending in the same loop: polling memory another thread or the
            // GPU will change (on the console the others run meanwhile on other hardware
            // threads; here the poller would take its share of the one host thread)
            let thread = &mut self.kernel.scheduler.threads[index];
            let polling = ran >= budget && thread.note_quantum_end(thread.state.pc);
            thread.backoff_until = if self.yielded && ran <= IDLE_TURN_INSTRUCTIONS || polling {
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

    /// Runs the GPU command processor and queues interrupts (CP packets, vertical blanks).
    fn service_graphics(&mut self, now: u64) -> Result<(), frey_cpu::memory::MemoryFault> {
        if let Some(bundle) = self.kernel.variables.time_stamp_bundle {
            let since_boot = self.kernel.clock.interrupt_time();
            crate::kernel::variables::refresh_time_stamp(
                &mut self.memory,
                bundle,
                since_boot,
                now,
            )?;
        }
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
        if graphics.last_frames != frames_before && graphics.present_times.len() < PRESENT_LOG_LIMIT {
            graphics.present_times.push(self.kernel.clock.elapsed_nanos());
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
            graphics.pending.push_back((graphics::SOURCE_VBLANK, processor));
            graphics.vblanks += 1;
            let period = match graphics.vblank_ticks {
                0 => graphics::VBLANK_TICKS,
                ticks => ticks,
            };
            // The next vblank after now in the same phase: one interrupt for the vblanks a late
            // turn missed (deadline = now fired a second one on the next turn)
            let missed = (now - graphics.next_vblank) / period + 1;
            graphics.next_vblank += missed * period;
        }
        if !graphics.pending.is_empty() && graphics.interrupt_event != 0 {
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
        state.time_base = self.kernel.clock.time_base();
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
                if steps >= budget {
                    self.yielded = true;
                    break;
                }
                continue;
            }
            // twi 31,r0,20: the debug-print service (DbgPrint, an ANSI_STRING* in r3). Without
            // a debugger the console goes on; the text is noted (Fable II's Bink warning,
            // 82CCA3F0)
            if exit == (Exit::Trap { word: DEBUG_PRINT_TRAP }) {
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
                    self.yielded = true;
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
        *self.samples.entry((thread_id, state.pc)).or_default() +=
            state.retired_instructions - before;
        // Debugging (env FREY_REGS_AT=<hex pc>): a thread's registers the first few times a
        // quantum ends there — the state of a loop the hot spots point at
        static REGS_AT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        static REGS_PRINTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if let Some(at) = *REGS_AT.get_or_init(|| {
            std::env::var("FREY_REGS_AT").ok().and_then(|v| u32::from_str_radix(&v, 16).ok())
        }) {
            if state.pc == at && REGS_PRINTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3 {
                let gprs: Vec<String> =
                    (0..32).map(|i| format!("r{i}={:08X}", state.gpr[i] as u32)).collect();
                println!("regs at {at:08X} thread {thread_id}: {}", gprs.join(" "));
            }
        }
        self.kernel.scheduler.threads[index].state = state;
        (steps, stop)
    }

    /// Ends thread `index`: its object becomes signaled; the main thread ends the run.
    fn exit_thread(&mut self, index: usize, code: u32) -> Option<Stop> {
        self.wake_pending = true;
        let kthread = self.kernel.scheduler.threads[index].block.kthread;
        self.kernel.scheduler.threads[index].status = ThreadStatus::Exited(code);
        if let Err(fault) = objects::set_signal_state(&mut self.memory, kthread, 1) {
            return Some(Stop::Cpu {
                exit: Exit::MemoryFault(fault),
                pc: 0,
                thread: index as u32,
            });
        }
        (index == 0).then_some(Stop::Exited(code))
    }

    /// Debugging (`FREY_TRACE_PC`): the traced instructions thread `thread_id` ran in its
    /// turn, with their registers and the word each points at (when mapped), into the kernel log (the first TRACED_PC_LINES; the parallel
    /// run keeps them in the journal instead)
    fn log_traced_pcs(&mut self, thread_id: u32) {
        // At most FREY_TRACE_LIMIT lines (shared with import tracing)
        for record in frey_cpu::jit::trace::take_traces() {
            if self.traced >= trace_limit() {
                continue;
            }
            // Debugging (env FREY_WATCH_OBJECT=<hex pc>,<hex offset>,<hex length>): writes to
            // that part of the object r3 holds at the traced pc are watched from then on
            if let Some((pc, offset, length, register)) = watch_object() {
                if record.pc == pc {
                    let index = frey_cpu::jit::trace::REGISTERS.iter().position(|&r| r as u32 == register);
                    let start = record.registers[index.expect("a traced register")].wrapping_add(offset);
                    if crate::memory::watched::range().map(|range| range.0) != Some(start) {
                        crate::memory::watched::set_range(start, start + length);
                        self.memory.mark_watched_range();
                    }
                }
            }
            self.traced += 1;
            // Debugging (env FREY_TRACE_PEEK=<reg>:<hex offset>[:<hex offset>...],...): at each
            // traced instruction the four floats at register + offsets (a pointer at each
            // offset but the last)
            if let Ok(spec) = std::env::var("FREY_TRACE_PEEK") {
                for chain in spec.split(',') {
                    let mut parts = chain.split(':');
                    let register: u32 = parts.next().and_then(|r| r.parse().ok()).unwrap_or(0);
                    let index = frey_cpu::jit::trace::REGISTERS.iter().position(|&r| r as u32 == register);
                    let Some(index) = index else { continue };
                    let mut at = record.registers[index];
                    let offsets: Vec<u32> = parts.filter_map(|o| u32::from_str_radix(o, 16).ok()).collect();
                    for (place, offset) in offsets.iter().enumerate() {
                        at = at.wrapping_add(*offset);
                        if place + 1 < offsets.len() {
                            at = self.memory.read_u32(at).unwrap_or(0);
                        }
                    }
                    let floats: Vec<f32> = (0..4)
                        .map(|i| f32::from_bits(self.memory.read_u32(at + 4 * i).unwrap_or(0)))
                        .collect();
                    eprintln!("peek pc {:08X} {chain} at {at:08X}: {floats:?} t {:.2}", record.pc, record.nanos as f64 / 1e9);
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
            self.kernel
                .log
                .push(format!(
                    "pc {:08X} thread {thread_id}: {} lr {:08X} at {:.2} s",
                    record.pc,
                    registers.join(" "),
                    record.lr,
                    record.nanos as f64 / 1e9
                ));
        }
    }

    /// Runs the HLE function behind the thunk at `call_site` for thread `index`.
    fn call_import(&mut self, index: usize, state: &mut ThreadState, call_site: u32) -> AfterCall {
        // A kernel call may signal objects other threads wait on
        self.wake_pending = true;
        let thread_id = self.kernel.scheduler.threads[index].block.id;
        if let Some(function) = self.kernel.internal_calls.get(&call_site).copied() {
            return self.finish_call(index, state, call_site, None, function);
        }
        let Some(&slot) = self.import_by_site.get(&call_site) else {
            return AfterCall::Stop(Stop::Cpu {
                exit: Exit::SystemCall { level: 0 },
                pc: call_site,
                thread: thread_id,
            });
        };
        let entry = &mut self.imports[slot];
        entry.calls += 1;
        let (calls, function) = (entry.calls, entry.function);
        let all = self.trace_import.as_deref() == Some("*");
        if all {
            if let Some(text) = &self.trace_after {
                let opened = self.kernel.files.log.iter().rev().take(1).any(|line| {
                    line.starts_with("open") && line.to_ascii_lowercase().contains(text.as_str())
                });
                if opened {
                    self.trace_after = None;
                }
            }
        }
        let skipped = all
            && self.imports[slot]
                .import
                .name
                .is_some_and(|name| self.trace_skip.iter().any(|skip| skip == name));
        let traced_all =
            all && !skipped && self.trace_after.is_none() && self.traced < trace_limit();
        if traced_all {
            self.traced += 1;
        }
        // FREY_TRACE_IMPORT=<name>[,<name>...]: those imports (or * for all)
        let named = self.trace_import.as_deref().is_some_and(|list| {
            self.imports[slot].import.name.is_some_and(|name| list.split(',').any(|item| item == name))
        });
        if traced_all || (named && calls <= trace_limit()) {
            self.tracing_call = true;
            let name = self.imports[slot].import.display_name();
            let callers: Vec<String> =
                self.guest_callers(state).iter().map(|address| format!("{address:08X}")).collect();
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
        let Some(function) = function else {
            return AfterCall::Stop(Stop::UnimplementedImport {
                arguments: std::array::from_fn(|i| state.gpr[3 + i]),
                caller: state.lr as u32,
                import: self.imports[slot].import.clone(),
                thread: thread_id,
            });
        };
        let after = self.finish_call(index, state, call_site, Some(slot), function);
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
            let Ok(caller) = self.memory.read_u32(frame) else { break };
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
        for (site, import) in std::mem::take(&mut self.kernel.modules.new_thunks) {
            let function = import.name.and_then(|name| hle::find(&import.library, name));
            self.import_by_site.insert(site, self.imports.len());
            self.imports.push(ImportSlot { import, function, calls: 0 });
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
        if std::mem::take(&mut self.tracing_call) {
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
                let since = (
                    self.kernel.clock.system_time(),
                    state.lr as u32,
                    caller,
                );
                let thread = &mut self.kernel.scheduler.threads[index];
                thread.status = ThreadStatus::Waiting(wait);
                thread.waiting_since = Some(since);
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
        }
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

    fn empty_system() -> System {
        System {
            memory: GuestMemory::new(), data: Default::default(), image: Default::default(),
            kernel: Default::default(), cpu: Jit::interpreter_only(), imports: Vec::new(),
            import_by_site: Default::default(), retired_instructions: 0,
            samples: Default::default(), wake_pending: false, turns: 0, yielded: false,
            trace_import: None, thread_time: Default::default(), graphics_nanos: 0,
            trace_after: None, trace_skip: Vec::new(), debug_prints: 0, traced: 0,
            tracing_call: false,
            worker_time: Default::default(),
            last_housekeeping: 0,
            journal: Vec::new(),
            live: None,
        }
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
        eprintln!("late vblank: now={late}, next={}", system.kernel.graphics.next_vblank);
        system.service_graphics(late + 1).unwrap();
        eprintln!("100ns later: pending={}, next={}", system.kernel.graphics.pending.len(), system.kernel.graphics.next_vblank);
        assert_eq!(system.kernel.graphics.pending.len(), 1, "Coalescing missed vblanks must advance to a future deadline");
    }
}
