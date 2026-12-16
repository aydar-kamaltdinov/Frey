// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The Xbox 360 system around the CPU: guest memory, the XEX loader and the HLE kernel.
//!
//! [`System`] owns one title: executable loading, guest memory, the HLE kernel and scheduling.
//! Guest threads run through the AArch64 JIT (or interpreter fallback), either on one host
//! thread or persistent parallel workers. A separate GPU thread consumes commands through a
//! shared memory view. Ownership and synchronization contracts are in `docs/architecture.md`.

pub mod address_map;
pub mod device_heat;
pub mod enhancements;
pub mod gpu_thread;
pub mod hle;
pub mod host_priority;
pub mod kernel;
pub mod live;
pub mod loader;
pub mod memory;
pub mod system;
pub mod system_data;

pub use system::{Launch, Stop, System};
