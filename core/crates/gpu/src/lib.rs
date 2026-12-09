// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The Xenos GPU (Obsidian "Frey/10 GPU Xenos").
//!
//! - [`registers`]: the register file games reach through the MMIO window, named registers;
//! - [`display`]: the display controller's gamma ramp;
//! - [`pm4`]: command packets (type 0/1/2/3) and type-3 opcodes;
//! - [`command_processor`]: executes the ring buffer and indirect buffers against a [`bus::GpuBus`]
//!   (physical memory + registers), records state and counts what it cannot do yet;
//! - [`replay`]: recording the renderer's inputs and replaying them (`frey-replay`).
//!
//! Register numbers and opcodes come from freedreno's rnndb (`adreno-a2xx.xml`,
//! `adreno-common.xml`, `adreno-pm4.xml`, MIT): Adreno 2xx descends from Xenos. Behaviour of the
//! ring buffer follows the homebrew drivers libxenon and gpu-005 (Free60).

pub mod bus;
pub mod command_processor;
pub mod compressed;
pub mod display;
pub mod edram;
pub mod fast_hash;
pub mod freeze_journal;
pub mod half_float;
pub mod pm4;
pub mod registers;
pub mod renderer;
pub mod replay;
mod ring_publication;
pub mod shader;
mod shader_early;
pub mod texture;
pub mod tiling;
