// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XMA decoder functions of xboxkrnl.exe: the kernel's way to the decoder's contexts
//! (`memory::xma_decoder` has their words), which newer titles change themselves. Signatures
//! are inferred from call sites, each noted.

use frey_cpu::memory::{Memory, MemoryFault};
use frey_gpu::bus::physical_address;

use super::super::{status, Call, Failure, Outcome};
use crate::memory::map::PHYSICAL_64K_BASE;
use crate::memory::xma::CONTEXT_BYTES;
use crate::memory::xma_decoder::{
    Then, INPUT_VALID, OFFSET_MASK, OUTPUT_VALID, PACKET_COUNT_MASK, STEREO,
};
use crate::memory::GuestMemory;

/// Context words (`memory::xma_decoder`)
const WORD_INPUT_OFFSET: u32 = 2;
const WORD_INPUT_BUFFERS: u32 = 5;
const WORD_OUTPUT_RING: u32 = 7;
const WORD_WORK_BUFFER: u32 = 8;
const WORD_OUTPUT_READ: u32 = 9;
/// w0: the output ring's size and the write offset, w1: the sample rate
const RING_SIZE_SHIFT: u32 = 22;
const WRITE_OFFSET_SHIFT: u32 = 27;
const SAMPLE_RATE_SHIFT: u32 = 27;
/// Output offsets and the ring's size, in blocks of 256 bytes
const BLOCKS_MASK: u32 = 31;

/// XMACreateContext(XMA_CONTEXT** out) → NTSTATUS (NFS 825E07E8: r3 = address of the slot)
pub fn xma_create_context(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(0);
    // Contexts come from the hardware's array: titles with their own XMA code number them
    // by their place in it (`memory::xma`)
    let array = call.memory.xma_context_array();
    let Some(number) = call.memory.xma().take_free() else {
        return Ok(Outcome::Return(status::NO_MEMORY as u64));
    };
    let context = PHYSICAL_64K_BASE | (array + number * CONTEXT_BYTES);
    call.memory.write(context, &[0; CONTEXT_BYTES as usize])?;
    call.memory.xma().reset.insert(number);
    call.memory.write_u32(out, context)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// XMAReleaseContext(XMA_CONTEXT*)
pub fn xma_release_context(call: &mut Call) -> Result<Outcome, Failure> {
    let context = call.argument_u32(0);
    if let Some(number) = number_of(call.memory, context) {
        call.memory.xma().release(number);
    }
    Ok(Outcome::Return(0))
}

/// The number of the context at guest address `context`
fn number_of(memory: &GuestMemory, context: u32) -> Option<u32> {
    memory.xma().number_of(physical_address(context))
}

/// The XMA calls workers make most (Far Cry 3: 6 million in a few minutes, each a question
/// about one context), answered without the kernel's lock (`fast_calls`)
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
    memory: &mut GuestMemory,
    query: XmaQuery,
    context: u32,
) -> Result<u32, MemoryFault> {
    let Some(number) = number_of(memory, context) else {
        return Ok(0);
    };
    let word = |memory: &mut GuestMemory, index: u32| memory.read_u32(context + 4 * index);
    Ok(match query {
        XmaQuery::Enable => {
            let enable = |memory: &mut GuestMemory| {
                memory.xma().enable(number);
                Ok(0)
            };
            memory.with_xma_context(number, enable, Then::Decode)?
        }
        // The decoder works inside the calls that start it, so none is on the context once
        // this one has its turn: there is nothing to wait for
        XmaQuery::Disable => {
            let disable = |memory: &mut GuestMemory| {
                memory.xma().enabled.remove(&number);
                Ok(0)
            };
            memory.with_xma_context(number, disable, Then::Nothing)?
        }
        XmaQuery::IsInputBuffer0Valid => u32::from(word(memory, 0)? & INPUT_VALID[0] != 0),
        XmaQuery::IsInputBuffer1Valid => u32::from(word(memory, 0)? & INPUT_VALID[1] != 0),
        XmaQuery::IsOutputBufferValid => u32::from(word(memory, 1)? & OUTPUT_VALID != 0),
        XmaQuery::OutputBufferReadOffset => word(memory, WORD_OUTPUT_READ)? & BLOCKS_MASK,
        XmaQuery::OutputBufferWriteOffset => word(memory, 0)? >> WRITE_OFFSET_SHIFT,
    })
}

/// A query through the kernel (`answer`)
fn query(call: &mut Call, query: XmaQuery) -> Result<Outcome, Failure> {
    let context = call.argument_u32(0);
    let result = answer(call.memory, query, context)?;
    Ok(Outcome::Return(result as u64))
}

/// Puts `value` in the bits `mask` of word `index` of the context in r3 (unknown contexts are
/// ignored); an enabled context goes on decoding with it
fn set_bits(call: &mut Call, index: u32, mask: u32, value: u32) -> Result<Outcome, Failure> {
    set_words(call, &[(index, mask, value)])
}

/// `set_bits` of several words (word, mask, value) at once
fn set_words(call: &mut Call, words: &[(u32, u32, u32)]) -> Result<Outcome, Failure> {
    let context = call.argument_u32(0);
    if let Some(number) = number_of(call.memory, context) {
        let change = |memory: &mut GuestMemory| {
            for &(index, mask, value) in words {
                let address = context + 4 * index;
                let word = memory.read_u32(address)?;
                memory.write_u32(address, word & !mask | value & mask)?;
            }
            Ok(())
        };
        call.memory.with_xma_context(number, change, Then::Decode)?;
    }
    Ok(Outcome::Return(0))
}

/// The code of a sample rate in w1; XMA_CONTEXT_INIT has the code itself or the rate in Hz
fn sample_rate_code(rate: u32) -> u32 {
    match rate {
        0..=3 => rate,
        ..=24_000 => 0,
        ..=32_000 => 1,
        ..=44_100 => 2,
        _ => 3,
    }
}

/// XMAInitializeContext(XMA_CONTEXT*, XMA_CONTEXT_INIT*) → NTSTATUS: a fresh context
/// XMA_CONTEXT_INIT as NFS MW fills it (825E0E8C): +0/+8 input buffers 0/1, +4/+12 their
/// packet counts, +16 input read offset (bits), +20 output buffer, +24 its size in 256-byte
/// blocks, +28 work buffer, +32 subframes, +36 channels - 1, +40 sample rate.
pub fn xma_initialize_context(call: &mut Call) -> Result<Outcome, Failure> {
    let (context, init) = (call.argument_u32(0), call.argument_u32(1));
    let Some(number) = number_of(call.memory, context) else {
        return Ok(Outcome::Return(status::SUCCESS as u64));
    };
    let mut fields = [0u32; 11];
    if init != 0 {
        for (index, field) in fields.iter_mut().enumerate() {
            *field = call.memory.read_u32(init + 4 * index as u32)?;
        }
    }
    let [input0, packets0, input1, packets1, input_offset, output, blocks, work, _subframes, channels, rate] =
        fields;
    let mut words = [0u32; (CONTEXT_BYTES / 4) as usize];
    words[0] = packets0 & PACKET_COUNT_MASK | (blocks & BLOCKS_MASK) << RING_SIZE_SHIFT;
    words[1] = packets1 & PACKET_COUNT_MASK | sample_rate_code(rate) << SAMPLE_RATE_SHIFT;
    if channels != 0 {
        words[1] |= STEREO;
    }
    words[WORD_INPUT_OFFSET as usize] = input_offset & OFFSET_MASK;
    for (index, address) in [
        (WORD_INPUT_BUFFERS, input0),
        (WORD_INPUT_BUFFERS + 1, input1),
        (WORD_OUTPUT_RING, output),
        (WORD_WORK_BUFFER, work),
    ] {
        words[index as usize] = physical_address(address);
    }
    let change = |memory: &mut GuestMemory| {
        for (index, &word) in words.iter().enumerate() {
            memory.write_u32(context + 4 * index as u32, word)?;
        }
        let mut xma = memory.xma();
        xma.enabled.remove(&number);
        xma.kernel_driven.insert(number);
        xma.reset.insert(number);
        Ok(())
    };
    call.memory
        .with_xma_context(number, change, Then::Nothing)?;
    Ok(Outcome::Return(status::SUCCESS as u64))
}

/// XMASetInputBuffer0/1(XMA_CONTEXT*, buffer, packet count)
fn set_input_buffer(call: &mut Call, buffer: u32) -> Result<Outcome, Failure> {
    let (address, packets) = (call.argument_u32(1), call.argument_u32(2));
    let address = physical_address(address);
    set_words(
        call,
        &[
            (buffer, PACKET_COUNT_MASK, packets),
            (WORD_INPUT_BUFFERS + buffer, u32::MAX, address),
        ],
    )
}

pub fn xma_set_input_buffer0(call: &mut Call) -> Result<Outcome, Failure> {
    set_input_buffer(call, 0)
}

pub fn xma_set_input_buffer1(call: &mut Call) -> Result<Outcome, Failure> {
    set_input_buffer(call, 1)
}

/// XMASetInputBuffer0/1Valid(XMA_CONTEXT*)
pub fn xma_set_input_buffer0_valid(call: &mut Call) -> Result<Outcome, Failure> {
    set_bits(call, 0, INPUT_VALID[0], INPUT_VALID[0])
}

pub fn xma_set_input_buffer1_valid(call: &mut Call) -> Result<Outcome, Failure> {
    set_bits(call, 0, INPUT_VALID[1], INPUT_VALID[1])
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
    set_bits(call, 1, OUTPUT_VALID, OUTPUT_VALID)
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
    set_bits(call, WORD_OUTPUT_READ, BLOCKS_MASK, offset)
}

/// XMASetInputBufferReadOffset(XMA_CONTEXT*, offset): in bits
pub fn xma_set_input_buffer_read_offset(call: &mut Call) -> Result<Outcome, Failure> {
    let offset = call.argument_u32(1);
    set_bits(call, WORD_INPUT_OFFSET, OFFSET_MASK, offset)
}

/// XMAGetInputBufferReadOffset(XMA_CONTEXT*): in bits
pub fn xma_get_input_buffer_read_offset(call: &mut Call) -> Result<Outcome, Failure> {
    let context = call.argument_u32(0);
    if number_of(call.memory, context).is_none() {
        return Ok(Outcome::Return(0));
    }
    let word = call.memory.read_u32(context + 4 * WORD_INPUT_OFFSET)?;
    Ok(Outcome::Return(u64::from(word & OFFSET_MASK)))
}

/// XMASetLoopData(XMA_CONTEXT*, XMA_LOOP_DATA*): the decoder does not apply loops
pub fn xma_set_loop_data(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("XMASetLoopData: loops are not applied");
    Ok(Outcome::Return(0))
}

/// XMAEnableContext(XMA_CONTEXT*)
pub fn xma_enable_context(call: &mut Call) -> Result<Outcome, Failure> {
    query(call, XmaQuery::Enable)
}

/// XMADisableContext(XMA_CONTEXT*, BOOL wait) (NFS 825E083C: r4 = 1, 825E09A4: r4 = 0)
pub fn xma_disable_context(call: &mut Call) -> Result<Outcome, Failure> {
    query(call, XmaQuery::Disable)
}

/// XMABlockWhileInUse(XMA_CONTEXT*): the decoder is done with a context when the call that
/// started it returns
pub fn xma_block_while_in_use(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}
