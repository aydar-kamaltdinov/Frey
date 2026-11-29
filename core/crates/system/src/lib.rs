// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The Xbox 360 system around the CPU: guest memory, the XEX loader and the HLE kernel.
//!
//! [`System`] owns one title: it loads the executable, prepares the main thread and runs it on
//! the interpreter, dispatching import calls to the HLE kernel. Threads, scheduling and the GPU
//! come in later stages (Obsidian "Frey/03 План этапов").

pub mod address_map;
pub mod device_heat;
pub mod gpu_thread;
pub mod hle;
pub mod host_priority;
pub mod kernel;
pub mod live;
pub mod loader;
pub mod memory;
pub mod system;
pub mod system_data;

pub use system::{Stop, System};
