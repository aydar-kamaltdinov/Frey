// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XMA decoder functions of xboxkrnl.exe (see `kernel::audio`; silent until the audio stage).
//! Signatures are inferred from call sites, each noted.

use frey_cpu::memory::Memory;

use frey_cpu::memory::MemoryFault;

use super::super::{status, Call, Failure, Outcome};
use crate::kernel::audio::{XmaContext, XmaContexts, CONTEXT_SIZE};
use crate::memory::map::PHYSICAL_64K_BASE;

/// XMACreateContext(XMA_CONTEXT** out) → NTSTATUS (NFS 825E07E8: r3 = address of the slot)
pub fn xma_create_context(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(0);
    // Contexts come from the hardware's array: titles with their own XMA code number them
    // by their place in it (`memory::xma`)
    let array = call.memory.xma_context_array();
    let Some(number) = call.memory.xma().take_free() else {
        return Ok(Outcome::Return(status::NO_MEMORY as u64));
    };
    let physical = array + number * CONTEXT_SIZE;
    for offset in (0..CONTEXT_SIZE).step_by(4) {
        call.memory
            .write_u32(PHYSICAL_64K_BASE | (physical + offset), 0)?;
    }
    let context = PHYSICAL_64K_BASE | physical;
    lock(&call.kernel.audio.contexts).insert(context, XmaContext::default());
    call.memory.write_u32(out, context)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// XMAReleaseContext(XMA_CONTEXT*)
pub fn xma_release_context(call: &mut Call) -> Result<Outcome, Failure> {
    let context = call.argument_u32(0);
    lock(&call.kernel.audio.contexts).remove(&context);
    let array = call.memory.xma_context_array();
    let physical = context & crate::memory::map::PHYSICAL_MASK;
    if physical >= array {
        call.memory.xma().release((physical - array) / CONTEXT_SIZE);
    }
    Ok(Outcome::Return(0))
}

fn lock(
    contexts: &XmaContexts,
) -> std::sync::MutexGuard<'_, crate::address_map::AddressMap<XmaContext>> {
    contexts.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// The XMA calls workers make most (Far Cry 3: 6 million in a few minutes, each a question
/// about one context), answered with only the contexts' lock (`fast_calls`) as through the
/// kernel
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum XmaQuery {
    Enable,
    Disable,
    IsInputBuffer0Valid,
    IsInputBuffer1Valid,
    IsOutputBufferValid,
    OutputBufferReadOffset,
    OutputBufferWriteOffset,
}

impl XmaQuery {
    pub(crate) fn by_name(name: &str) -> Option<Self> {
        Some(match name {
            "XMAEnableContext" => Self::Enable,
            "XMADisableContext" => Self::Disable,
            "XMAIsInputBuffer0Valid" => Self::IsInputBuffer0Valid,
            "XMAIsInputBuffer1Valid" => Self::IsInputBuffer1Valid,
            "XMAIsOutputBufferValid" => Self::IsOutputBufferValid,
            "XMAGetOutputBufferReadOffset" => Self::OutputBufferReadOffset,
            "XMAGetOutputBufferWriteOffset" => Self::OutputBufferWriteOffset,
            _ => return None,
        })
    }
}

/// `query` on the context at guest address `context` (unknown contexts answer 0): the result
/// for r3
pub(crate) fn answer(
    contexts: &XmaContexts,
    memory: &mut impl Memory,
    query: XmaQuery,
    context: u32,
) -> Result<u32, MemoryFault> {
    let mut contexts = lock(contexts);
    let Some(state) = contexts.get_mut(&context) else {
        return Ok(0);
    };
    let result = match query {
        // Enabling consumes what is pending; the blocks it moves the write offset over are
        // filled with silence like any others (they kept old bytes before)
        XmaQuery::Enable | XmaQuery::Disable => {
            state.enabled = query == XmaQuery::Enable;
            0
        }
        XmaQuery::IsInputBuffer0Valid => state.input_valid[0] as u32,
        XmaQuery::IsInputBuffer1Valid => state.input_valid[1] as u32,
        XmaQuery::IsOutputBufferValid => state.output_valid as u32,
        XmaQuery::OutputBufferReadOffset => state.output_read_offset,
        XmaQuery::OutputBufferWriteOffset => state.output_write_offset,
    };
    for (address, length) in state.consume() {
        for offset in (0..length).step_by(4) {
            memory.write_u32(address + offset, 0)?;
        }
    }
    Ok(result)
}

/// A query through the kernel (`answer`)
fn query(call: &mut Call, query: XmaQuery) -> Result<Outcome, Failure> {
    note_silent(call);
    let context = call.argument_u32(0);
    let result = answer(&call.kernel.audio.contexts, call.memory, query, context)?;
    Ok(Outcome::Return(result as u64))
}

fn note_silent(call: &mut Call) {
    call.kernel
        .note_once_keyed(crate::kernel::NOTE_XMA_SILENT, || {
            "XMA: decoding is silent (input consumed at once, the output ring filled with silence)"
                .to_string()
        });
}

/// Applies `change` to the context in r3 (unknown contexts are ignored) and returns `result`
/// of it; logs once that decoding is silent.
fn with_context<T: Into<u64>>(
    call: &mut Call,
    change: impl FnOnce(&mut crate::kernel::audio::XmaContext) -> T,
) -> Result<Outcome, Failure> {
    note_silent(call);
    let context = call.argument_u32(0);
    let (result, silence) = match lock(&call.kernel.audio.contexts).get_mut(&context) {
        Some(state) => {
            let result = change(state).into();
            (result, state.consume())
        }
        None => (0, Vec::new()),
    };
    for (address, length) in silence {
        for offset in (0..length).step_by(4) {
            call.memory.write_u32(address + offset, 0)?;
        }
    }
    Ok(Outcome::Return(result))
}

/// XMAInitializeContext(XMA_CONTEXT*, XMA_CONTEXT_INIT*) → NTSTATUS: a fresh context
/// XMA_CONTEXT_INIT as NFS MW fills it (825E0E8C): +0/+8 input buffers 0/1, +4/+12 their
/// packet counts, +16 input read offset (bits), +20 output buffer, +24 its size in 256-byte
/// blocks, +28 work buffer, +32 subframes, +36 channels - 1, +40 sample rate.
pub fn xma_initialize_context(call: &mut Call) -> Result<Outcome, Failure> {
    let init = call.argument_u32(1);
    let read = |call: &mut Call, offset: u32| -> Result<u32, Failure> {
        if init == 0 {
            return Ok(0);
        }
        Ok(call.memory.read_u32(init + offset)?)
    };
    let input = [
        (read(call, 0)?, read(call, 4)?),
        (read(call, 8)?, read(call, 12)?),
    ];
    let input_read_offset = read(call, 16)?;
    let (output_buffer, output_blocks) = (read(call, 20)?, read(call, 24)?);
    with_context(call, |state| {
        *state = crate::kernel::audio::XmaContext {
            input,
            input_read_offset,
            output_buffer,
            output_blocks,
            ..Default::default()
        };
        status::SUCCESS
    })
}

/// XMASetInputBuffer0/1(XMA_CONTEXT*, buffer, packet count)
pub fn xma_set_input_buffer0(call: &mut Call) -> Result<Outcome, Failure> {
    let (buffer, size) = (call.argument_u32(1), call.argument_u32(2));
    with_context(call, |state| {
        state.input[0] = (buffer, size);
        0u32
    })
}

pub fn xma_set_input_buffer1(call: &mut Call) -> Result<Outcome, Failure> {
    let (buffer, size) = (call.argument_u32(1), call.argument_u32(2));
    with_context(call, |state| {
        state.input[1] = (buffer, size);
        0u32
    })
}

/// XMASetInputBuffer0/1Valid(XMA_CONTEXT*)
pub fn xma_set_input_buffer0_valid(call: &mut Call) -> Result<Outcome, Failure> {
    with_context(call, |state| {
        state.input_valid[0] = true;
        0u32
    })
}

pub fn xma_set_input_buffer1_valid(call: &mut Call) -> Result<Outcome, Failure> {
    with_context(call, |state| {
        state.input_valid[1] = true;
        0u32
    })
}

/// XMAIsInputBuffer0/1Valid(XMA_CONTEXT*) → BOOL
pub fn xma_is_input_buffer0_valid(call: &mut Call) -> Result<Outcome, Failure> {
    query(call, XmaQuery::IsInputBuffer0Valid)
}

pub fn xma_is_input_buffer1_valid(call: &mut Call) -> Result<Outcome, Failure> {
    query(call, XmaQuery::IsInputBuffer1Valid)
}

/// XMASetOutputBufferValid(XMA_CONTEXT*)
pub fn xma_set_output_buffer_valid(call: &mut Call) -> Result<Outcome, Failure> {
    with_context(call, |state| {
        state.output_valid = true;
        0u32
    })
}

/// XMAIsOutputBufferValid(XMA_CONTEXT*) → BOOL
pub fn xma_is_output_buffer_valid(call: &mut Call) -> Result<Outcome, Failure> {
    query(call, XmaQuery::IsOutputBufferValid)
}

/// XMAGetOutputBufferReadOffset / XMAGetOutputBufferWriteOffset(XMA_CONTEXT*): in 256-byte
/// blocks
pub fn xma_get_output_buffer_read_offset(call: &mut Call) -> Result<Outcome, Failure> {
    query(call, XmaQuery::OutputBufferReadOffset)
}

pub fn xma_get_output_buffer_write_offset(call: &mut Call) -> Result<Outcome, Failure> {
    query(call, XmaQuery::OutputBufferWriteOffset)
}

/// XMASetOutputBufferReadOffset(XMA_CONTEXT*, offset)
pub fn xma_set_output_buffer_read_offset(call: &mut Call) -> Result<Outcome, Failure> {
    let offset = call.argument_u32(1);
    with_context(call, |state| {
        state.output_read_offset = offset;
        0u32
    })
}

/// XMASetInputBufferReadOffset(XMA_CONTEXT*, offset)
pub fn xma_set_input_buffer_read_offset(call: &mut Call) -> Result<Outcome, Failure> {
    let offset = call.argument_u32(1);
    with_context(call, |state| {
        state.input_read_offset = offset;
        0u32
    })
}

/// XMASetLoopData(XMA_CONTEXT*, XMA_LOOP_DATA*): looping is not decoded
pub fn xma_set_loop_data(call: &mut Call) -> Result<Outcome, Failure> {
    with_context(call, |_| 0u32)
}

/// XMAEnableContext(XMA_CONTEXT*)
pub fn xma_enable_context(call: &mut Call) -> Result<Outcome, Failure> {
    query(call, XmaQuery::Enable)
}

/// XMADisableContext(XMA_CONTEXT*, BOOL wait) (NFS 825E083C: r4 = 1, 825E09A4: r4 = 0).
/// Nothing is in flight while decoding is silent, so waiting returns at once.
pub fn xma_disable_context(call: &mut Call) -> Result<Outcome, Failure> {
    query(call, XmaQuery::Disable)
}

/// XMABlockWhileInUse(XMA_CONTEXT*): the silent decoder never holds a context
pub fn xma_block_while_in_use(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}
