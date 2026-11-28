// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The kernel's LZX decompression interface (LDI, as in the Cabinet SDK):
//! LDICreateDecompression(UINT* block max, LZXCONFIGURATION*, alloc, free, UINT* source min,
//! HANDLE*, ...), LDIDecompress(handle, source, source size, destination, UINT* result size),
//! LDIResetDecompression(handle), LDIDestroyDecompression(handle); 0 is success. Each
//! LDIDecompress call is one LZX frame (at most 32 KiB out); the `lzxd` crate decodes it.
//! Forza Horizon 2's SpeechFacade unpacks its speech data so (89140E40).

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};

const SUCCESS: u64 = 0;
/// MDI_ERROR_FAILED (any non-zero is a failure)
const FAILED: u64 = 1;
/// Largest frame an LZX block decodes to
const FRAME_SIZE: u32 = 0x8000;
/// Source bytes one frame may take (LZX's worst case: a frame and a little more)
const SOURCE_MIN: u32 = FRAME_SIZE + 6144;
/// Window sizes below this are given as a power of two, above as bytes
const LOG2_LIMIT: u32 = 32;
/// Bytes behind a handle (a unique address in system data)
const HANDLE_SIZE: u32 = 16;

pub fn ldi_create_decompression(call: &mut Call) -> Result<Outcome, Failure> {
    let (block_max, configuration) = (call.argument_u32(0), call.argument_u32(1));
    let (source_min, handle_out) = (call.argument_u32(4), call.argument_u32(5));
    let window = call.memory.read_u32(configuration)?;
    let bytes = if window < LOG2_LIMIT {
        1u32 << window
    } else {
        window
    };
    let Ok(size) = frey_formats::xex::image::window(bytes) else {
        return Err(Failure::Unsupported(format!("LZX window {window:#x}")));
    };
    let handle = call.data.allocate(call.memory, HANDLE_SIZE)?;
    call.kernel.lzx.insert(handle, lzxd::Lzxd::new(size));
    if block_max != 0 && call.memory.read_u32(block_max)? == 0 {
        call.memory.write_u32(block_max, FRAME_SIZE)?;
    }
    if source_min != 0 {
        call.memory.write_u32(source_min, SOURCE_MIN)?;
    }
    call.memory.write_u32(handle_out, handle)?;
    Ok(Outcome::Return(SUCCESS))
}

pub fn ldi_decompress(call: &mut Call) -> Result<Outcome, Failure> {
    let (handle, source, source_size) = (
        call.argument_u32(0),
        call.argument_u32(1),
        call.argument_u32(2),
    );
    let (destination, result) = (call.argument_u32(3), call.argument_u32(4));
    let wanted = call.memory.read_u32(result)?.min(FRAME_SIZE);
    let mut chunk = vec![0u8; source_size as usize];
    call.memory.read(source, &mut chunk)?;
    let Some(decoder) = call.kernel.lzx.get_mut(&handle) else {
        return Ok(Outcome::Return(FAILED));
    };
    let output = match decoder.decompress_next(&chunk, wanted as usize) {
        Ok(output) => output.to_vec(),
        Err(error) => {
            call.kernel.log.push(format!("LDIDecompress: {error:?}"));
            return Ok(Outcome::Return(FAILED));
        }
    };
    call.memory.write_bytes(destination, &output)?;
    call.memory.write_u32(result, output.len() as u32)?;
    Ok(Outcome::Return(SUCCESS))
}

pub fn ldi_reset_decompression(call: &mut Call) -> Result<Outcome, Failure> {
    match call.kernel.lzx.get_mut(&call.argument_u32(0)) {
        Some(decoder) => {
            decoder.reset();
            Ok(Outcome::Return(SUCCESS))
        }
        None => Ok(Outcome::Return(FAILED)),
    }
}

pub fn ldi_destroy_decompression(call: &mut Call) -> Result<Outcome, Failure> {
    let removed = call.kernel.lzx.remove(&call.argument_u32(0)).is_some();
    Ok(Outcome::Return(if removed { SUCCESS } else { FAILED }))
}
