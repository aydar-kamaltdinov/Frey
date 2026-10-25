//! One running title: memory, kernel state and the guest threads, run by the scheduler.

use std::collections::BTreeMap;
use std::time::Duration;

use frey_cpu::interpreter::{Exit, Interpreter};
use frey_cpu::memory::Memory;
use frey_cpu::state::ThreadState;
use frey_formats::xex::Xex;

use crate::hle::{self, Call, Failure, Outcome};
use crate::kernel::objects::{self, ObjectType};
use crate::kernel::scheduler::{GuestThread, ThreadStatus};
use crate::kernel::thread_block::ThreadBlock;
use crate::kernel::Kernel;
use crate::loader::{self, Import, LoadError, LoadedImage, BLR, SC};
use crate::memory::GuestMemory;
use crate::system_data::SystemData;

/// Instructions a thread runs before the scheduler moves on
const QUANTUM: u64 = 10_000;
/// Bytes kept free above the initial stack pointer (back chain and LR save area of the ABI)
pub const STACK_RESERVE: u32 = 0x100;
/// VSCR non-Java mode: Xenon vector code runs with denormals flushed
pub const VSCR_NON_JAVA: u32 = 1 << 16;
/// Longest host sleep while every thread waits for a deadline
const MAX_IDLE_SLEEP: Duration = Duration::from_millis(5);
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
    interpreter: Interpreter,
    /// How many times each import was called
    pub import_calls: BTreeMap<String, u64>,
    pub retired_instructions: u64,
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
    }))
}

impl System {
    /// Loads `xex`; `disc` is the game's volume, mounted as the disc device.
    pub fn load(
        xex: &Xex,
        disc: Option<std::sync::Arc<dyn frey_formats::volume::Volume>>,
    ) -> Result<Self, LoadError> {
        let mut memory = GuestMemory::new();
        let mut data = SystemData::default();
        let image = loader::load(xex, &mut memory, &mut data)?;

        let exit_stub = data.allocate(&mut memory, 8)?;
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
        create_thread(
            &mut memory,
            &mut data,
            &mut kernel,
            image.stack_size,
            image.entry_point,
            &[],
            false,
        )?;

        Ok(Self {
            memory,
            data,
            image,
            kernel,
            interpreter: Interpreter::new(),
            import_calls: BTreeMap::new(),
            retired_instructions: 0,
        })
    }

    pub fn interpreter(&self) -> &Interpreter {
        &self.interpreter
    }

    /// The title's first thread.
    pub fn main_thread(&self) -> &GuestThread {
        &self.kernel.scheduler.threads[0]
    }

    /// Runs the guest threads for at most `max_steps` instructions in total.
    pub fn run(&mut self, max_steps: u64) -> Stop {
        let mut steps = 0u64;
        loop {
            if steps >= max_steps {
                return Stop::StepLimit;
            }
            let now = self.kernel.clock.system_time();
            let woken = self
                .kernel
                .timers
                .fire(&mut self.memory, now)
                .and_then(|()| self.kernel.scheduler.wake(&mut self.memory, now));
            if let Err(fault) = woken {
                return Stop::Cpu {
                    exit: Exit::MemoryFault(fault),
                    pc: 0,
                    thread: 0,
                };
            }
            let Some(index) = self.kernel.scheduler.next_runnable() else {
                let deadlines = [
                    self.kernel.scheduler.earliest_deadline(),
                    self.kernel.timers.earliest(),
                ];
                match deadlines.into_iter().flatten().min() {
                    Some(deadline) => {
                        let wait = deadline.saturating_sub(now) / TICKS_PER_MICROSECOND;
                        std::thread::sleep(Duration::from_micros(wait).min(MAX_IDLE_SLEEP));
                        continue;
                    }
                    None => return Stop::Deadlock,
                }
            };
            let budget = QUANTUM.min(max_steps - steps);
            let (ran, stop) = self.run_thread(index, budget);
            steps += ran;
            if let Some(stop) = stop {
                return stop;
            }
        }
    }

    /// Runs thread `index` for up to `budget` instructions.
    fn run_thread(&mut self, index: usize, budget: u64) -> (u64, Option<Stop>) {
        let mut state = std::mem::take(&mut self.kernel.scheduler.threads[index].state);
        state.time_base = self.kernel.clock.time_base();
        let thread_id = self.kernel.scheduler.threads[index].block.id;
        let before = state.retired_instructions;
        let mut stop = None;
        let mut steps = 0;
        while steps < budget {
            steps += 1;
            let Some(exit) = self.interpreter.step(&mut state, &mut self.memory) else {
                continue;
            };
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
                AfterCall::EndQuantum => break,
                AfterCall::Stop(reason) => {
                    stop = Some(reason);
                    break;
                }
            }
        }
        self.retired_instructions += state.retired_instructions - before;
        self.kernel.scheduler.threads[index].state = state;
        (steps, stop)
    }

    /// Ends thread `index`: its object becomes signaled; the main thread ends the run.
    fn exit_thread(&mut self, index: usize, code: u32) -> Option<Stop> {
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

    /// Runs the HLE function behind the thunk at `call_site` for thread `index`.
    fn call_import(&mut self, index: usize, state: &mut ThreadState, call_site: u32) -> AfterCall {
        let thread_id = self.kernel.scheduler.threads[index].block.id;
        if let Some(function) = self.kernel.internal_calls.get(&call_site).copied() {
            return self.finish_call(index, state, call_site, None, function);
        }
        let Some(import) = self.image.thunks.get(&call_site).cloned() else {
            return AfterCall::Stop(Stop::Cpu {
                exit: Exit::SystemCall { level: 0 },
                pc: call_site,
                thread: thread_id,
            });
        };
        *self.import_calls.entry(import.display_name()).or_default() += 1;
        let function = import
            .name
            .and_then(|name| hle::find(&import.library, name));
        let Some(function) = function else {
            return AfterCall::Stop(Stop::UnimplementedImport {
                arguments: std::array::from_fn(|i| state.gpr[3 + i]),
                caller: state.lr as u32,
                import,
                thread: thread_id,
            });
        };
        self.finish_call(index, state, call_site, Some(import), function)
    }

    /// Calls `function` for thread `index` and applies its outcome; `import` names it in stops.
    fn finish_call(
        &mut self,
        index: usize,
        state: &mut ThreadState,
        call_site: u32,
        import: Option<Import>,
        function: hle::Function,
    ) -> AfterCall {
        let thread_id = self.kernel.scheduler.threads[index].block.id;
        let import = import.unwrap_or_else(|| Import {
            library: "system".into(),
            ordinal: 0,
            name: Some("internal call"),
        });
        let mut call = Call {
            state,
            memory: &mut self.memory,
            data: &mut self.data,
            kernel: &mut self.kernel,
            image: &self.image,
        };
        let outcome = function(&mut call);
        match outcome {
            Ok(Outcome::Return(value)) => {
                state.gpr[3] = value;
                AfterCall::Continue
            }
            Ok(Outcome::Yield(value)) => {
                state.gpr[3] = value;
                AfterCall::EndQuantum
            }
            Ok(Outcome::Retry) => {
                state.pc = call_site;
                AfterCall::EndQuantum
            }
            Ok(Outcome::Wait(wait)) => {
                self.kernel.scheduler.threads[index].status = ThreadStatus::Waiting(wait);
                AfterCall::EndQuantum
            }
            Ok(Outcome::ExitThread(code)) => match self.exit_thread(index, code) {
                Some(stop) => AfterCall::Stop(stop),
                None => AfterCall::EndQuantum,
            },
            Err(Failure::Memory(fault)) => AfterCall::Stop(Stop::ImportFailed {
                import,
                reason: format!("guest memory fault at {:08X}", fault.address),
                thread: thread_id,
            }),
            Err(Failure::Unsupported(reason)) => AfterCall::Stop(Stop::ImportFailed {
                import,
                reason,
                thread: thread_id,
            }),
        }
    }
}
