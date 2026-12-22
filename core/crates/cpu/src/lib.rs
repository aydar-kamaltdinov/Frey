// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The Xenon CPU of the Xbox 360: three PowerPC 64 cores, two hardware threads each, with the
//! VMX128 vector extension (128 vector registers).
//!
//! - [`isa`]: the instruction set as one declarative table, with the decoder and disassembler
//!   derived from it;
//! - [`state`] and [`memory`]: what one hardware thread sees;
//! - [`interpreter`]: executes table rows; rows without an implementation stop with
//!   `Exit::Unimplemented` naming the mnemonic.

pub mod fastmem;
pub mod interpreter;
pub mod isa;
pub mod jit;
pub mod memory;
pub mod state;
#[cfg(test)]
mod test_engines;
mod vmx;
