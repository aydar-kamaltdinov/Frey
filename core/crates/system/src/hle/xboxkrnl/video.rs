// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Graphics functions of xboxkrnl.exe (Vd*), see `kernel::graphics` and `frey_gpu`.
//! Signatures from NFS call sites: VdInitializeEngines(flags, PVOID init callback, ...)
//! (825A860C: the callback writes GPU registers), VdSetGraphicsInterruptCallback(callback,
//! context) (825A8620; the callback takes (source, context), 825979A8).
//!
//! The interrupt thread runs this stub (`r31` = the block `{callback}`):
//! `sc` (wait for an interrupt) · `sc` (take one: r3 = source or -1, r4 = context) ·
//! `cmpwi r3,-1` · `beq` back · `lwz r12,0(r31)` · `mtctr r12` · `bctrl` · `b` back.

use frey_cpu::memory::Memory;

use super::super::{status, Call, Failure, Outcome};
use crate::kernel::objects::{self, ObjectType, EVENT_SIZE};
use crate::kernel::scheduler::{Wait, WaitKind};
use crate::system::create_thread;

const SC: u32 = 0x4400_0002;
/// Stub words after the two `sc`
const STUB_BODY: [u32; 6] = [
    0x2C03_FFFF,
    0x4182_FFF4,
    0x819F_0000,
    0x7D89_03A6,
    0x4E80_0421,
    0x4BFF_FFE4,
];
const NO_SOURCE: u64 = u32::MAX as u64;
const CALLBACK_REGISTER: usize = 31;
const STUB_STACK_SIZE: u32 = 0x4000;

/// VdInitializeEngines: the title's init callback programs GPU registers; it runs in place of
/// the kernel function and returns straight to the caller
pub fn vd_initialize_engines(call: &mut Call) -> Result<Outcome, Failure> {
    let callback = call.argument_u32(1);
    if callback == 0 {
        return Ok(Outcome::Return(1));
    }
    Ok(Outcome::TailCall {
        target: callback,
        arguments: Vec::new(),
    })
}

pub fn vd_shutdown_engines(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// Internal call: wait until an interrupt is pending
pub fn wait_for_interrupt(call: &mut Call) -> Result<Outcome, Failure> {
    if !call.kernel.graphics.pending.is_empty() {
        return Ok(Outcome::Return(status::SUCCESS as u64));
    }
    Ok(Outcome::Wait(Wait {
        objects: vec![call.kernel.graphics.interrupt_event],
        kind: WaitKind::Any,
        deadline: None,
    }))
}

/// Internal call: take the next source (r3) with the callback's context (r4)
pub fn take_interrupt(call: &mut Call) -> Result<Outcome, Failure> {
    let graphics = &mut call.kernel.graphics;
    let Some((_, context)) = graphics.interrupt_callback else {
        return Ok(Outcome::Return(NO_SOURCE));
    };
    let Some((source, processor)) = graphics.pending.pop_front() else {
        return Ok(Outcome::Return(NO_SOURCE));
    };
    // The handler runs as if on the interrupted processor (its PCR's processor number)
    let processor_address =
        call.state.gpr[13] as u32 + crate::kernel::layout::pcr::PROCESSOR_NUMBER;
    call.memory.write_u8(processor_address, processor)?;
    // The handler tells a vblank from a command processor interrupt by this status bit
    let status = if source == crate::kernel::graphics::SOURCE_VBLANK {
        frey_gpu::registers::DISPLAY_VBLANK_PENDING
    } else {
        0
    };
    call.memory
        .gpu_registers
        .set(frey_gpu::registers::DISPLAY_INTERRUPT_STATUS, status);
    let graphics = &mut call.kernel.graphics;
    if graphics.pending.is_empty() {
        let event = graphics.interrupt_event;
        objects::set_signal_state(call.memory, event, 0)?;
    }
    call.state.gpr[4] = context as u64;
    if let Some(count) = call.kernel.graphics.delivered.get_mut(source as usize) {
        *count += 1;
    }
    Ok(Outcome::Return(source as u64))
}

/// VdSetGraphicsInterruptCallback(callback, context)
pub fn vd_set_graphics_interrupt_callback(call: &mut Call) -> Result<Outcome, Failure> {
    let callback = call.argument_u32(0);
    let context = call.argument_u32(1);
    let first = call.kernel.graphics.interrupt_callback.is_none();
    call.kernel.graphics.interrupt_callback = (callback != 0).then_some((callback, context));
    if !first || callback == 0 {
        if let Some(block) = call.kernel.graphics_callback_block {
            call.memory.write_u32(block, callback)?;
        }
        return Ok(Outcome::Return(0));
    }
    let event = call.data.allocate(call.memory, EVENT_SIZE)?;
    objects::initialize(call.memory, event, ObjectType::SynchronizationEvent, 0)?;
    let block = call.data.allocate(call.memory, 4)?;
    call.memory.write_u32(block, callback)?;
    let stub = call
        .data
        .allocate_code(call.memory, 4 * (2 + STUB_BODY.len() as u32))?;
    call.memory.write_u32(stub, SC)?;
    call.memory.write_u32(stub + 4, SC)?;
    for (index, word) in STUB_BODY.iter().enumerate() {
        call.memory.write_u32(stub + 8 + 4 * index as u32, *word)?;
    }
    call.kernel.internal_calls.insert(stub, wait_for_interrupt);
    call.kernel.internal_calls.insert(stub + 4, take_interrupt);
    call.kernel.graphics.interrupt_event = event;
    call.kernel.graphics.next_vblank = call.kernel.clock.system_time();
    call.kernel.graphics_callback_block = Some(block);
    // Interrupts arrive on the processor that registered the callback (assumption: NFS's D3D
    // worker waits on the per-processor event of the registering processor)
    let processor_address =
        call.state.gpr[13] as u32 + crate::kernel::layout::pcr::PROCESSOR_NUMBER;
    let processor = call.memory.read_u8(processor_address)?;
    let index = create_thread(
        call.memory,
        call.data,
        call.kernel,
        STUB_STACK_SIZE,
        stub,
        &[],
        false,
    )?;
    let thread = &call.kernel.scheduler.threads[index];
    let interrupt_pcr = thread.block.pcr;
    call.kernel.scheduler.threads[index].state.gpr[CALLBACK_REGISTER] = block as u64;
    // Scheduled on that processor too (the worker of `System::run_parallel`)
    call.kernel.scheduler.threads[index].affinity = 1 << processor;
    call.memory.write_u8(
        interrupt_pcr + crate::kernel::layout::pcr::PROCESSOR_NUMBER,
        processor,
    )?;
    call.kernel.graphics.interrupt_processor = processor;
    call.kernel
        .log
        .push(format!("graphics interrupts on processor {processor}"));
    Ok(Outcome::Return(0))
}

/// Words a title reserves for VdSwap's packets (NFS 82598B60 reserves 64 before calling it)
const SWAP_PACKET_WORDS: u32 = 64;
/// VdSwap writes one PM4 NOP over its reserved space; the payload starts with this marker so
/// the command processor knows where a frame ends. Real hardware would skip a NOP the same way.
pub use frey_gpu::pm4::SWAP_MARKER;
/// Type-3 NOP header with `count` payload words
const fn nop_header(count: u32) -> u32 {
    0xC000_0000 | ((count - 1) << 16) | (0x10 << 8)
}

/// VdSetSystemCommandBuffer(descriptor): recorded only
pub fn vd_set_system_command_buffer(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel.log.push(format!(
        "VdSetSystemCommandBuffer({:08X})",
        call.argument_u32(0)
    ));
    Ok(Outcome::Return(0))
}

/// VdSetSystemCommandBufferGpuIdentifierAddress(address): recorded only
pub fn vd_set_system_command_buffer_gpu_identifier_address(
    call: &mut Call,
) -> Result<Outcome, Failure> {
    call.kernel.log.push(format!(
        "VdSetSystemCommandBufferGpuIdentifierAddress({:08X})",
        call.argument_u32(0)
    ));
    Ok(Outcome::Return(0))
}

/// VdInitializeRingBuffer(physical base, log2 of the size in qwords) (NFS 82598430)
pub fn vd_initialize_ring_buffer(call: &mut Call) -> Result<Outcome, Failure> {
    let base = call.argument_u32(0);
    let size_log2 = call.argument_u32(1);
    let dwords = 1u32 << (size_log2 + 1);
    call.memory.gpu_registers.reset_ring_publication(0);
    call.kernel.graphics.processor().set_ring(base, dwords);
    call.memory
        .gpu_registers
        .set(frey_gpu::registers::CP_RB_WPTR, 0);
    call.memory.gpu_registers.reset_ring_publication(dwords);
    call.kernel
        .log
        .push(format!("ring buffer {base:08X}, {dwords:#x} dwords"));
    Ok(Outcome::Return(0))
}

/// VdEnableRingBufferRPtrWriteBack(physical address, log2 block size) (NFS 82598468)
pub fn vd_enable_ring_buffer_rptr_write_back(call: &mut Call) -> Result<Outcome, Failure> {
    let address = call.argument_u32(0) & frey_gpu::bus::PHYSICAL_MASK;
    call.kernel.graphics.processor().read_pointer_writeback = Some(address);
    call.kernel.log.push(format!(
        "rptr write-back {address:08X} (block log2 {})",
        call.argument_u32(1)
    ));
    Ok(Outcome::Return(0))
}

/// System display descriptor size: Forza Horizon 2's D3D runtime allocates and clears 0x94
/// bytes at 82B72430; Gears of War also explicitly clears 0x94 bytes at 8223EA88.
/// This is an inline structure, not a pointer-sized output. In particular, +8 selects a
/// system-owned scanout surface (82B72548), bypassing the title's gamma ramp.
const SYSTEM_COMMAND_BUFFER_BYTES: usize = 0x94;

/// VdGetSystemCommandBuffer(descriptor, DWORD* value): no system display layer is active.
pub fn vd_get_system_command_buffer(call: &mut Call) -> Result<Outcome, Failure> {
    let descriptor = call.argument_u32(0);
    let value = call.argument_u32(1);
    write_inactive_system_buffer(call.memory, descriptor, value)?;
    Ok(Outcome::Return(0))
}

fn write_inactive_system_buffer(
    memory: &mut impl Memory,
    descriptor: u32,
    value: u32,
) -> Result<(), frey_cpu::memory::MemoryFault> {
    if descriptor != 0 {
        memory.write(descriptor, &[0; SYSTEM_COMMAND_BUFFER_BYTES])?;
    }
    if value != 0 {
        memory.write_u32(value, 0)?;
    }
    Ok(())
}

/// VdSwap(command buffer, ...): writes the frame marker NOP into the reserved space; the other
/// arguments (front buffer fetch constant, sizes) are kept in its payload for the renderer
/// The journal clock's time of the last VdSwap (f64 bits; 0 before the first)
static LAST_SWAP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn vd_swap(call: &mut Call) -> Result<Outcome, Failure> {
    let buffer = call.argument_u32(0);
    let payload = SWAP_PACKET_WORDS - 1;
    call.memory.write_u32(buffer, nop_header(payload))?;
    let mut words = [0u32; (SWAP_PACKET_WORDS - 1) as usize];
    words[..2].copy_from_slice(&SWAP_MARKER);
    for index in 1..8 {
        words[1 + index] = call.argument_u32(index);
    }
    // The renderer gets the front buffer itself (physical base of the image r4's fetch
    // constant describes), read here where guest virtual addresses resolve
    let constant = call.argument_u32(1);
    let mut constant_words = [0u32; frey_gpu::texture::WORDS];
    for (index, word) in constant_words.iter_mut().enumerate() {
        *word = call
            .memory
            .read_u32(constant + 4 * index as u32)
            .unwrap_or(0);
    }
    words[2] = frey_gpu::texture::FetchConstant::decode(&constant_words).base;
    for (index, word) in words.iter().enumerate() {
        call.memory
            .write_u32(buffer + 4 * (index as u32 + 1), *word)?;
    }
    call.kernel.graphics.swaps_requested += 1;
    // The freeze journal: the title's own frames far apart (its code, not our presenting)
    let now = frey_gpu::freeze_journal::seconds();
    let last = LAST_SWAP.swap(now.to_bits(), std::sync::atomic::Ordering::Relaxed);
    let last = f64::from_bits(last);
    if last > 0.0 && (now - last) * 1e3 >= frey_gpu::freeze_journal::FREEZE_MS {
        let lr = call.state.lr as u32;
        frey_gpu::freeze_journal::note(last, now, || {
            format!("title asked for no frame (VdSwap, from {lr:08X})")
        });
    }
    // r4: the front buffer's texture fetch constant (NFS 82598B98: device + 0x10)
    call.kernel.graphics.front_buffer_constant = Some(call.argument_u32(1));
    Ok(Outcome::Return(0))
}

/// VdPersistDisplay: nothing to keep across titles
pub fn vd_persist_display(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// Ordinal 0x1DF: unnamed in the name table (idaxex placeholder "KiApcNormalRoutineNop_0"); it
/// sits between VdTurnDisplayOn and VdWriteDVERegisterUlong in the alphabetical export order,
/// so it is a Vd* function. NFS (82598540-825985B4) builds a 19-word ME_INIT packet on the stack,
/// passes (packet, 19) here, then copies the same packet into the ring buffer: the kernel adjusts
/// the microcode init for the console. Our command processor needs no adjustment: no-op.
pub fn vd_prepare_me_init(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// VdQueryVideoMode(XVIDEO_MODE*): the same answer as XGetVideoMode
pub fn vd_query_video_mode(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(0);
    for (index, value) in crate::kernel::video::video_mode_words().iter().enumerate() {
        call.memory.write_u32(out + 4 * index as u32, *value)?;
    }
    Ok(Outcome::Return(0))
}

pub fn vd_query_video_flags(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(crate::kernel::video::video_flags() as u64))
}

/// VdCallGraphicsNotificationRoutines(type, data): calls routines registered with
/// VdRegisterGraphicsNotification. NFS registers none and the system (dashboard) side does not
/// exist, so the list is empty.
pub fn vd_call_graphics_notification_routines(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// Graphics ASIC revision reported to titles. NFS (825A8834) takes an extra hardware-setup path
/// when it is 16 or more; we report an early revision so no console-specific setup runs
/// (assumption: the exact numbering is unknown).
const GRAPHICS_ASIC_ID: u64 = 0x01;

pub fn vd_get_graphics_asic_id(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(GRAPHICS_ASIC_ID))
}

/// EDRAM and HSIO link bring-up (VdInitializeEDRAM, VdRetrainEDRAM, VdRetrainEDRAMWorker,
/// VdEnableDisableClockGating): analog training of the console's GPU links; there is nothing to
/// train, it always succeeds.
pub fn vd_hardware_setup_succeeds(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// VdIsHSIOTrainingSucceeded → TRUE
pub fn vd_is_hsio_training_succeeded(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(1))
}

/// VdGetCurrentDisplayGamma(DWORD* type, float* power) (NFS 825A2008 then builds a 256-entry
/// gamma ramp from the power). Type 1: sRGB. The D3D runtime converts the title's gamma ramp
/// from sRGB to the display's curve by this type (Gears of War 3 82AFD990): type 1 leaves it
/// as it is, type 2 (BT.709) and 0 darken it, type 3 applies the power. Assumption: type 1 with
/// a TV power curve of 2.22.
const DISPLAY_GAMMA_TYPE: u32 = 1;
const DISPLAY_GAMMA_POWER: f32 = 2.22;

pub fn vd_get_current_display_gamma(call: &mut Call) -> Result<Outcome, Failure> {
    let type_out = call.argument_u32(0);
    let power_out = call.argument_u32(1);
    call.memory.write_u32(type_out, DISPLAY_GAMMA_TYPE)?;
    call.memory
        .write_u32(power_out, DISPLAY_GAMMA_POWER.to_bits())?;
    Ok(Outcome::Return(0))
}

/// VdSetDisplayMode(...): the output mode is fixed (`kernel::video`), nothing changes
pub fn vd_set_display_mode(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

/// VdSetDisplayModeOverride(...): as VdSetDisplayMode, the output mode stays fixed
pub fn vd_set_display_mode_override(call: &mut Call) -> Result<Outcome, Failure> {
    call.kernel
        .note_once("VdSetDisplayModeOverride: the output mode stays fixed");
    Ok(Outcome::Return(0))
}

/// VdGetCurrentDisplayInformation(PDISPLAY_INFO): layout from xkelib
/// `kernel/kePrivateStructs.h` (`DISPLAY_INFO`, `sizeof == 0x58` / 88 bytes).
const DISPLAY_INFORMATION_SPAN: u32 = 0x58;
const DISPLAY_INFORMATION_FRONT_WIDTH: u32 = 0x00;
const DISPLAY_INFORMATION_FRONT_HEIGHT: u32 = 0x02;
const DISPLAY_INFORMATION_SCALER_X2: u32 = 0x10;
const DISPLAY_INFORMATION_SCALER_Y2: u32 = 0x14;
const DISPLAY_INFORMATION_SCALED_WIDTH: u32 = 0x18;
const DISPLAY_INFORMATION_SCALED_HEIGHT: u32 = 0x1C;
const DISPLAY_INFORMATION_DISPLAY_WIDTH: u32 = 0x48;
const DISPLAY_INFORMATION_DISPLAY_HEIGHT: u32 = 0x4A;
const DISPLAY_INFORMATION_REFRESH_RATE: u32 = 0x4C;
const DISPLAY_INFORMATION_INTERLACED: u32 = 0x50;
const DISPLAY_INFORMATION_ACTUAL_WIDTH: u32 = 0x56;

fn write_display_information(
    memory: &mut impl Memory,
    info: u32,
) -> Result<(), frey_cpu::memory::MemoryFault> {
    use crate::kernel::video::{HEIGHT, INTERLACED, REFRESH_RATE, WIDTH};
    memory.write(info, &[0; DISPLAY_INFORMATION_SPAN as usize])?;
    memory.write_u16(info + DISPLAY_INFORMATION_FRONT_WIDTH, WIDTH as u16)?;
    memory.write_u16(info + DISPLAY_INFORMATION_FRONT_HEIGHT, HEIGHT as u16)?;
    memory.write_u32(info + DISPLAY_INFORMATION_SCALER_X2, WIDTH)?;
    memory.write_u32(info + DISPLAY_INFORMATION_SCALER_Y2, HEIGHT)?;
    memory.write_u32(info + DISPLAY_INFORMATION_SCALED_WIDTH, WIDTH)?;
    memory.write_u32(info + DISPLAY_INFORMATION_SCALED_HEIGHT, HEIGHT)?;
    memory.write_u16(info + DISPLAY_INFORMATION_DISPLAY_WIDTH, WIDTH as u16)?;
    memory.write_u16(info + DISPLAY_INFORMATION_DISPLAY_HEIGHT, HEIGHT as u16)?;
    memory.write_u32(
        info + DISPLAY_INFORMATION_REFRESH_RATE,
        REFRESH_RATE.to_bits(),
    )?;
    memory.write_u32(info + DISPLAY_INFORMATION_INTERLACED, INTERLACED as u32)?;
    memory.write_u16(info + DISPLAY_INFORMATION_ACTUAL_WIDTH, WIDTH as u16)?;
    Ok(())
}

pub fn vd_get_current_display_information(call: &mut Call) -> Result<Outcome, Failure> {
    let info = call.argument_u32(0);
    write_display_information(call.memory, info)?;
    Ok(Outcome::Return(0))
}

/// VdInitializeScalerCommandBuffer(source rect, sizes..., output buffer (r9), ...) → number of
/// dwords written (NFS 825A7DAC copies that many words from the buffer into its own command
/// stream). The console's output scaler does not exist here; no commands are produced.
pub fn vd_initialize_scaler_command_buffer(_call: &mut Call) -> Result<Outcome, Failure> {
    Ok(Outcome::Return(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use frey_cpu::memory::FlatMemory;

    #[test]
    fn inactive_system_buffer_clears_stale_scanout_state_without_touching_neighbors() {
        let mut memory = FlatMemory::new(0x1000, 0x120);
        memory.bytes.fill(0xA5);
        write_inactive_system_buffer(&mut memory, 0x1010, 0x1004).unwrap();

        // The runtime branches on +8 after this call, even when the first word is zero.
        assert_eq!(memory.read_u32(0x1018).unwrap(), 0);
        assert!(memory.bytes[0x10..0xA4].iter().all(|&byte| byte == 0));
        assert_eq!(memory.read_u32(0x1004).unwrap(), 0);
        assert!(memory.bytes[..4]
            .iter()
            .chain(&memory.bytes[8..0x10])
            .chain(&memory.bytes[0xA4..])
            .all(|&byte| byte == 0xA5));

        // Optional outputs need not be mapped.
        write_inactive_system_buffer(&mut memory, 0, 0).unwrap();
    }

    #[test]
    fn display_information_matches_xkelib_layout() {
        use crate::kernel::video::{HEIGHT, REFRESH_RATE, WIDTH};
        let mut memory = FlatMemory::new(0x1000, 0x80);
        memory.bytes.fill(0x5A);
        write_display_information(&mut memory, 0x1000).unwrap();
        assert_eq!(memory.read_u16(0x1000).unwrap(), WIDTH as u16);
        assert_eq!(memory.read_u16(0x1002).unwrap(), HEIGHT as u16);
        assert_eq!(memory.read_u32(0x1010).unwrap(), WIDTH);
        assert_eq!(memory.read_u32(0x1014).unwrap(), HEIGHT);
        assert_eq!(memory.read_u32(0x1018).unwrap(), WIDTH);
        assert_eq!(memory.read_u32(0x101C).unwrap(), HEIGHT);
        assert_eq!(memory.read_u16(0x1048).unwrap(), WIDTH as u16);
        assert_eq!(memory.read_u16(0x104A).unwrap(), HEIGHT as u16);
        assert_eq!(memory.read_u32(0x104C).unwrap(), REFRESH_RATE.to_bits());
        assert_eq!(memory.read_u16(0x1056).unwrap(), WIDTH as u16);
        assert!(memory.bytes[0x58..].iter().all(|&byte| byte == 0x5A));
    }
}
