// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The HLE kernel: imported system functions run as host code.
//!
//! The loader turns each import thunk into `sc; blr`. When the CPU stops on such an `sc`, the
//! system looks the thunk up and calls the function registered for its name in [`FUNCTIONS`]
//! with the guest's argument registers (r3-r10, PowerPC ABI); the result goes to r3. An import
//! without an implementation stops the run and names itself with its arguments — the next
//! thing to implement.

pub mod names;
pub mod status;
pub(crate) mod xam;
pub(crate) mod xboxkrnl;

pub(crate) use xboxkrnl::critical_section::initialize_section as critical_section_initialize;
pub(crate) use xboxkrnl::critical_section::waits_report as critical_section_waits;
pub(crate) use xboxkrnl::critical_section::{leave_section_uncontended, try_enter_section};
pub(crate) use xboxkrnl::process::PROCESS_TYPE_TITLE;

use frey_cpu::memory::MemoryFault;
use frey_cpu::state::ThreadState;

use crate::kernel::Kernel;
use crate::loader::LoadedImage;
use crate::memory::GuestMemory;
use crate::system_data::SystemData;

/// Everything an HLE function may touch.
pub struct Call<'a> {
    pub state: &'a mut ThreadState,
    pub memory: &'a mut GuestMemory,
    pub data: &'a mut SystemData,
    pub kernel: &'a mut Kernel,
    pub image: &'a LoadedImage,
}

impl Call<'_> {
    /// Argument `index` (0 = r3)
    pub fn argument(&self, index: usize) -> u64 {
        self.state.gpr[3 + index]
    }

    pub fn argument_u32(&self, index: usize) -> u32 {
        self.argument(index) as u32
    }

    /// The calling guest thread's KTHREAD address (from its PCR), as the console identifies
    /// owners of critical sections and TLS values
    pub fn current_thread(&mut self) -> u32 {
        use crate::kernel::layout::pcr;
        use frey_cpu::memory::Memory;
        let pcr_address = self.state.gpr[13] as u32;
        self.memory
            .read_u32(pcr_address + pcr::CURRENT_THREAD)
            .unwrap_or(pcr_address)
    }

    /// Return addresses of the calling guest code, innermost first: LR, then the back chain from
    /// r1 (each frame's word 0 is the caller's r1, the caller's LR saved at -8 of that frame)
    pub fn backtrace(&mut self, frames: usize) -> Vec<u32> {
        use frey_cpu::memory::Memory;
        const SAVED_LINK: u32 = 8;
        let mut addresses = vec![self.state.lr as u32];
        let mut frame = self.state.gpr[1] as u32;
        while addresses.len() < frames {
            let Ok(caller) = self.memory.read_u32(frame) else {
                break;
            };
            if caller <= frame {
                break;
            }
            match self.memory.read_u32(caller.wrapping_sub(SAVED_LINK)) {
                Ok(link) if link != 0 => addresses.push(link),
                _ => break,
            }
            frame = caller;
        }
        addresses
    }
}

#[derive(Debug)]
pub enum Outcome {
    /// Return to the caller with this value in r3
    Return(u64),
    /// Park the thread until the wait completes; its NTSTATUS goes to r3.
    /// All objects must already be registered by the scheduler under the
    /// dispatcher lock (evaluate_marking or wait_for_signal).
    Wait(crate::kernel::scheduler::Wait),
    /// Return `value` and let other threads run
    Yield(u64),
    /// A zero-interval delay explicitly yields the processor.
    YieldZero,
    /// Continue in guest code at `target` with these arguments (r3...); it returns to the caller
    TailCall { target: u32, arguments: Vec<u64> },
    /// Run the call again on the thread's next quantum (a lock another thread holds)
    Retry,
    /// Repeat this call on the new processor as soon as the worker returns the registers.
    Migrate,
    /// The calling thread ends with this exit code
    ExitThread(u32),
}

#[derive(Debug)]
pub enum Failure {
    Memory(MemoryFault),
    /// The function is registered but cannot handle these arguments yet
    Unsupported(String),
    /// The title stopped itself (a bug check, a return to the dashboard, a launch of another
    /// executable): why, in words
    TitleStopped(String),
}

impl From<MemoryFault> for Failure {
    fn from(fault: MemoryFault) -> Self {
        Failure::Memory(fault)
    }
}

pub type Function = fn(&mut Call) -> Result<Outcome, Failure>;

/// Implementations by library: (library file name, its table of (export name, function)).
const LIBRARIES: &[(&str, &[(&str, Function)])] = &[
    ("xboxkrnl.exe", xboxkrnl::FUNCTIONS),
    ("xam.xex", xam::FUNCTIONS),
];

pub fn find(library: &str, name: &str) -> Option<Function> {
    LIBRARIES
        .iter()
        .filter(|(file, _)| file.eq_ignore_ascii_case(library))
        .flat_map(|(_, functions)| functions.iter())
        .find(|(export, _)| *export == name)
        .map(|(_, function)| *function)
}
