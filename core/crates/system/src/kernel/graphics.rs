// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Graphics state of the kernel: the GPU command processor, the title's interrupt callback and
//! the queue of interrupt sources delivered to it.
//!
//! Interrupt sources (assumption, Obsidian "Frey/10 GPU Xenos"): 0 = vertical blank (60 Hz),
//! 1 = a PM4 INTERRUPT packet. The callback runs on a system guest thread of the highest
//! priority (`hle::xboxkrnl::video::INTERRUPT_PRIORITY`), which takes its processor from the
//! title's threads below DPC level at the end of their slice.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::gpu_thread::GpuThread;

use frey_gpu::command_processor::CommandProcessor;

pub const SOURCE_VBLANK: u32 = 0;
pub const SOURCE_COMMAND_PROCESSOR: u32 = 1;
/// Hardware threads (three cores, two threads each) and the bits of an interrupt mask
pub const PROCESSORS: u8 = 6;
pub const PROCESSOR_MASK: u32 = (1 << PROCESSORS) - 1;
/// FILETIME ticks between vertical blanks at 60 Hz
pub const VBLANK_TICKS: u64 = 166_667;

#[derive(Default)]
pub struct Graphics {
    /// The command processor: run between CPU turns, or by `gpu_thread` on its own thread
    /// (then locked only now and then: setup, reports, screenshots)
    pub processor: Arc<Mutex<CommandProcessor>>,
    pub gpu_thread: Option<GpuThread>,
    /// The frame count at the last service, to notice new frames
    pub last_frames: u64,
    /// Shared code of the interrupt thread, installed once.
    pub interrupt_stub: u32,
    /// (function, context) from VdSetGraphicsInterruptCallback
    pub interrupt_callback: Option<(u32, u32)>,
    /// Interrupts waiting for the callback: (source, the processor it is delivered on)
    pub pending: VecDeque<(u32, u8)>,
    /// The processor that registered the callback: vblanks are delivered there
    pub interrupt_processor: u8,
    /// Synchronization event the interrupt thread waits on (0 until it exists)
    pub interrupt_event: u32,
    /// FILETIME of the next vertical blank
    pub next_vblank: u64,
    pub vblanks: u64,
    pub swaps_requested: u64,
    /// Host time (ns since start) of each frame the GPU presented, for pacing reports
    pub present_times: Vec<u64>,
    /// The vblank period (`VBLANK_TICKS`; `FREY_VBLANK_HZ` overrides it for experiments)
    pub vblank_ticks: u64,
    /// How often the command processor ended a scheduler round in each state
    /// (None = idle, the ring empty)
    pub processor_states:
        frey_gpu::fast_hash::FastMap<Option<frey_gpu::command_processor::WaitState>, u64>,
    /// Guest address of the front buffer's texture fetch constant at the last VdSwap
    pub front_buffer_constant: Option<u32>,
    /// Interrupts handed to the title's callback, by source (vblank, command processor)
    pub delivered: [u64; 2],
}

impl Graphics {
    /// Hands the command processor its renderer
    pub fn attach_renderer(&mut self, renderer: Box<dyn frey_gpu::renderer::Renderer>) {
        self.processor().renderer = Some(renderer);
    }

    /// The command processor, locked (waits while the GPU thread is processing)
    pub fn processor(&self) -> MutexGuard<'_, CommandProcessor> {
        self.processor.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The command processor if no one holds it now (reports: a hung GPU thread holds it)
    pub fn try_processor(&self) -> Option<MutexGuard<'_, CommandProcessor>> {
        match self.processor.try_lock() {
            Ok(guard) => Some(guard),
            Err(std::sync::TryLockError::Poisoned(poison)) => Some(poison.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }

    /// Frames the command processor finished, without waiting for the GPU thread
    pub fn frames(&self) -> u64 {
        match &self.gpu_thread {
            Some(thread) => thread.frames(),
            None => self.processor().frames,
        }
    }
}
