// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Memory helpers of xboxkrnl.exe (RtlFillMemoryUlong, RtlZeroMemory, RtlCompareMemory, ...).
//! Signatures: Windows NT RTL.

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};

/// Largest block a single call may touch (guards against garbage lengths)
const MAX_LENGTH: u32 = 512 * 1024 * 1024;

fn length(call: &Call, index: usize) -> Result<u32, Failure> {
    let length = call.argument_u32(index);
    if length > MAX_LENGTH {
        return Err(Failure::Unsupported(format!(
            "memory block of {length:#x} bytes"
        )));
    }
    Ok(length)
}

/// RtlFillMemoryUlong(destination, length in bytes, ULONG pattern)
pub fn rtl_fill_memory_ulong(call: &mut Call) -> Result<Outcome, Failure> {
    let destination = call.argument_u32(0);
    let length = length(call, 1)?;
    let pattern = call.argument_u32(2).to_be_bytes();
    let bytes: Vec<u8> = pattern
        .iter()
        .copied()
        .cycle()
        .take((length & !3) as usize)
        .collect();
    call.memory.write_bytes(destination, &bytes)?;
    Ok(Outcome::Return(0))
}

/// RtlFillMemory(destination, length, byte)
pub fn rtl_fill_memory(call: &mut Call) -> Result<Outcome, Failure> {
    let destination = call.argument_u32(0);
    let length = length(call, 1)?;
    let value = call.argument(2) as u8;
    call.memory
        .write_bytes(destination, &vec![value; length as usize])?;
    Ok(Outcome::Return(0))
}

/// RtlZeroMemory(destination, length)
pub fn rtl_zero_memory(call: &mut Call) -> Result<Outcome, Failure> {
    let destination = call.argument_u32(0);
    let length = length(call, 1)?;
    call.memory
        .write_bytes(destination, &vec![0; length as usize])?;
    Ok(Outcome::Return(0))
}

/// RtlCopyMemory / RtlMoveMemory(destination, source, length): overlap-safe
pub fn rtl_move_memory(call: &mut Call) -> Result<Outcome, Failure> {
    let destination = call.argument_u32(0);
    let source = call.argument_u32(1);
    let length = length(call, 2)?;
    let mut bytes = vec![0; length as usize];
    call.memory.read(source, &mut bytes)?;
    call.memory.write_bytes(destination, &bytes)?;
    Ok(Outcome::Return(0))
}

/// RtlCompareMemory(a, b, length) → number of leading equal bytes
pub fn rtl_compare_memory(call: &mut Call) -> Result<Outcome, Failure> {
    let (a, b) = (call.argument_u32(0), call.argument_u32(1));
    let length = length(call, 2)?;
    let mut left = vec![0; length as usize];
    let mut right = vec![0; length as usize];
    call.memory.read(a, &mut left)?;
    call.memory.read(b, &mut right)?;
    let equal = left.iter().zip(&right).take_while(|(x, y)| x == y).count();
    Ok(Outcome::Return(equal as u64))
}

/// RtlCompareMemoryUlong(source, length, pattern) → bytes matching the pattern from the start
pub fn rtl_compare_memory_ulong(call: &mut Call) -> Result<Outcome, Failure> {
    let source = call.argument_u32(0);
    let length = length(call, 1)? & !3;
    let pattern = call.argument_u32(2);
    let mut matched = 0;
    while matched < length && call.memory.read_u32(source + matched)? == pattern {
        matched += 4;
    }
    Ok(Outcome::Return(matched as u64))
}
