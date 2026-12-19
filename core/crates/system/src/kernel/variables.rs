// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Initial contents of the kernel variables a title imports (the loader gives each a zeroed
//! block; see `loader`). Only variables whose zero state is wrong are listed:
//! - VdHSIOCalibrationLock: a critical section; zero would read as "held" (LockCount 0), NFS
//!   enters it around EDRAM retraining (825A97DC);
//! - VdGpuClockInMHz: Xenos runs at 500 MHz (public specification);
//! - KeTimeStampBundle: KTIME_STAMP_BUNDLE (xkelib): InterruptTime +0, SystemTime +8,
//!   TickCount +0x10 — refreshed by the system loop;
//! - XexExecutableModuleHandle: the address of the title's loader entry
//!   (`loader::module_entry`), also for a module that is the first to import it;
//! - ExLoadedCommandLine: the launch command line, empty here. Debugging (env
//!   FREY_COMMAND_LINE): that text, for titles' own debug switches (Forza Horizon 2's
//!   CForzaCommandLineParameters: `streamingmetrics`, `name=true`).

use frey_cpu::memory::{Memory, MemoryFault};

use super::timers::TICKS_PER_MILLISECOND;
use crate::loader::LoadedImage;
use crate::memory::GuestMemory;

const GPU_CLOCK_MHZ: u32 = 500;
const BUNDLE_INTERRUPT_TIME: u32 = 0x00;
const BUNDLE_SYSTEM_TIME: u32 = 0x08;
const BUNDLE_TICK_COUNT: u32 = 0x10;

/// Addresses of the variables the system keeps up to date
#[derive(Default)]
pub struct Variables {
    pub time_stamp_bundle: Option<u32>,
}

impl Variables {
    pub(crate) fn tick_count_address(&self) -> Option<u32> {
        self.time_stamp_bundle?.checked_add(BUNDLE_TICK_COUNT)
    }
}

/// Fills the variables `image` imports (`executable`: the title's loader entry); returns the
/// ones to refresh.
pub fn initialize(
    image: &LoadedImage,
    executable: u32,
    memory: &mut GuestMemory,
) -> Result<Variables, MemoryFault> {
    let mut variables = Variables::default();
    for (import, block) in &image.variables {
        match import.name {
            Some("VdHSIOCalibrationLock") => {
                crate::hle::critical_section_initialize(memory, *block, 0)?
            }
            Some("VdGpuClockInMHz") => memory.write_u32(*block, GPU_CLOCK_MHZ)?,
            Some("KeTimeStampBundle") => variables.time_stamp_bundle = Some(*block),
            Some("XexExecutableModuleHandle") => memory.write_u32(*block, executable)?,
            Some("ExLoadedCommandLine") => {
                if let Ok(text) = std::env::var("FREY_COMMAND_LINE") {
                    let limit = crate::loader::VARIABLE_BLOCK as usize - 1;
                    memory.write_bytes(*block, &text.as_bytes()[..text.len().min(limit)])?;
                }
            }
            _ => {}
        }
    }
    Ok(variables)
}

/// Writes the current times into KeTimeStampBundle.
pub fn refresh_time_stamp(
    memory: &mut GuestMemory,
    bundle: u32,
    since_boot: u64,
    system_time: u64,
) -> Result<(), MemoryFault> {
    memory.write_u64(bundle + BUNDLE_INTERRUPT_TIME, since_boot)?;
    memory.write_u64(bundle + BUNDLE_SYSTEM_TIME, system_time)?;
    memory.write_u32(
        bundle + BUNDLE_TICK_COUNT,
        (since_boot / TICKS_PER_MILLISECOND) as u32,
    )
}
