// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The Xenos register file: 0x8000 dword registers, byte offset = number × 4 in the MMIO window.
//! Numbers from freedreno rnndb (`adreno-common.xml`, `adreno-a2xx.xml`).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Registers in the file (the MMIO window is 0x20000 bytes)
pub const REGISTER_COUNT: usize = 0x8000;

// Command processor: ring buffer
pub const CP_RB_BASE: u32 = 0x01C0;
pub const CP_RB_CNTL: u32 = 0x01C1;
pub const CP_RB_RPTR_ADDR: u32 = 0x01C3;
pub const CP_RB_RPTR: u32 = 0x01C4;
pub const CP_RB_WPTR: u32 = 0x01C5;
// Scratch registers mirrored to memory (fences of the D3D runtime)
pub const SCRATCH_UMSK: u32 = 0x01DC;
pub const SCRATCH_ADDR: u32 = 0x01DD;
pub const SCRATCH_REG0: u32 = 0x0578;
pub const SCRATCH_REGISTER_COUNT: u32 = 8;
// Interrupts and status
pub const CP_INT_CNTL: u32 = 0x01F2;
pub const CP_INT_STATUS: u32 = 0x01F3;
pub const CP_INT_ACK: u32 = 0x01F4;
pub const RBBM_STATUS: u32 = 0x05D0;
/// Cache coherency of one memory range (COHER_SIZE, COHER_BASE), sizes and addresses in bytes
pub const COHER_SIZE_HOST: u32 = 0x0A2F;
pub const COHER_BASE_HOST: u32 = 0x0A30;
/// Bit 0 (L2_INVALIDATE) empties the whole texture cache
pub const TC_CNTL_STATUS: u32 = 0x0E00;
pub const TC_L2_INVALIDATE: u32 = 1;
pub const RBBM_INT_STATUS: u32 = 0x03B5;
// Indirect buffers
pub const CP_IB1_BASE: u32 = 0x0458;
pub const CP_IB1_BUFSZ: u32 = 0x0459;
pub const CP_IB2_BASE: u32 = 0x045A;
pub const CP_IB2_BUFSZ: u32 = 0x045B;
// Drawing state (context registers)
/// Display controller (AVIVO-like, Linux radeon `r500_reg.h`; byte offset = register × 4)
/// D1MODE_VIEWPORT_SIZE (0x6584): width << 16 | height
pub const D1MODE_VIEWPORT_SIZE: u32 = 0x1961;
/// 0x6530, not in the R500 headers: titles read it as the current scanline (low 14 bits;
/// NFS MW 82598848 divides it by the viewport height). Assumption from the title's code.
pub const DISPLAY_SCANLINE: u32 = 0x194C;
/// 0x6544, not in the R500 headers: NFS MW's interrupt handler (82597A44) treats an interrupt
/// as vblank only when bit 0 is set. Assumption from the title's code.
pub const DISPLAY_INTERRUPT_STATUS: u32 = 0x1951;
pub const DISPLAY_VBLANK_PENDING: u32 = 1 << 0;

pub const RB_SURFACE_INFO: u32 = 0x2000;
pub const RB_COLOR_INFO: u32 = 0x2001;
pub const RB_DEPTH_INFO: u32 = 0x2002;
pub const SQ_PROGRAM_CNTL: u32 = 0x2180;
pub const VGT_DRAW_INITIATOR: u32 = 0x21FC;
pub const RB_MODECONTROL: u32 = 0x2208;
pub const RB_COPY_CONTROL: u32 = 0x2318;
pub const RB_COPY_DEST_BASE: u32 = 0x2319;
pub const RB_COPY_DEST_PITCH: u32 = 0x231A;
pub const RB_COPY_DEST_INFO: u32 = 0x231B;
pub const RB_COPY_DEST_OFFSET: u32 = 0x231C;
pub const PA_CL_VPORT_XSCALE: u32 = 0x210F;
/// Fetch constants: 6 words per texture, 2 per vertex buffer (SET_CONSTANT type 1)
pub const VERTEX_FETCH_CONSTANTS: u32 = 0x4800;

/// RBBM_STATUS: GUI_ACTIVE (bit 31) clear means idle
pub const RBBM_STATUS_IDLE: u32 = 0;

/// The register file. Clones share it: the CPU's MMIO window and a command processor on its
/// own thread see one set of values. Ordinary accesses are relaxed. The ring write pointer
/// publishes command memory to the processor, even when it is already running.
#[derive(Clone)]
pub struct Registers {
    values: Arc<[AtomicU32]>,
    ring_publication: Option<Arc<Mutex<crate::ring_publication::RingPublication>>>,
    /// Direct CPU cache controls bypass the command processor's renderer callbacks.
    texture_mmio_epoch: Arc<AtomicU64>,
    /// Float constant vectors written since `take_constant_dirty` (bit n = vector n of 512)
    constant_dirty: Arc<[AtomicU64; 8]>,
    /// The display controller block (bytes 0x6000-0x67FF: scanout, gamma LUT): what the display
    /// hardware is told
    display: Arc<Mutex<Display>>,
}

/// Read-only view of shared MMIO words. A CPU clone may write any register,
/// so even a shader constant must be loaded atomically. A group of words
/// is not an atomic snapshot.
#[derive(Clone, Copy)]
pub struct RegisterRange<'a>(&'a [AtomicU32]);

impl RegisterRange<'_> {
    #[inline]
    pub fn read<const N: usize>(self, start: usize) -> Option<[u32; N]> {
        let words = self.0.get(start..)?.first_chunk::<N>()?;
        Some(std::array::from_fn(|i| words[i].load(Ordering::Relaxed)))
    }

    /// Copy only the run requested by the shader into the renderer's mirror.
    #[inline]
    pub fn copy_into(self, start: usize, target: &mut [u32]) {
        let words = &self.0[start..][..target.len()];
        for (out, word) in target.iter_mut().zip(words) {
            *out = word.load(Ordering::Relaxed);
        }
    }
}

/// Writes to the display controller block
#[derive(Clone, Default)]
pub struct Display {
    /// Per register (dword index): writes and the last value
    pub counts: std::collections::BTreeMap<u32, (u64, u32)>,
    pub gamma: crate::display::GammaLut,
}

/// Display controller registers (dword index): bytes 0x6000-0x67FF
const DISPLAY_FIRST: u32 = 0x6000 / 4;
const DISPLAY_END: u32 = 0x6800 / 4;

impl Default for Registers {
    fn default() -> Self {
        Self {
            values: (0..REGISTER_COUNT).map(|_| AtomicU32::new(0)).collect(),
            ring_publication: crate::ring_publication::enabled().then(Arc::default),
            texture_mmio_epoch: Arc::default(),
            constant_dirty: Arc::default(),
            display: Arc::default(),
        }
    }
}

/// The float constants: 256 vectors of the vertex shader, then 256 of the pixel shader
const FLOAT_CONSTANT_FIRST: u32 = 0x4000;
const FLOAT_CONSTANT_STAGE_WORDS: u32 = 0x400;

impl Registers {
    /// Publish all packet words before the command processor sees the new tail.
    pub fn publish_ring_pointer(&mut self, value: u32) {
        let tail = &self.values[CP_RB_WPTR as usize];
        if let Some(trace) = &self.ring_publication {
            let mut trace = trace.lock().unwrap_or_else(|poison| poison.into_inner());
            let previous = tail.swap(value, Ordering::Release);
            // Sample after the actual store, so the trace never credits an earlier time.
            trace.publish(previous, value, crate::freeze_journal::seconds());
        } else {
            tail.store(value, Ordering::Release);
        }
    }

    /// The processor may observe new work while draining the ring, without a wakeup.
    pub(crate) fn ring_write_pointer(&self) -> u32 {
        self.values[CP_RB_WPTR as usize].load(Ordering::Acquire)
    }

    /// Forget publication history across a ring configuration change.
    pub fn reset_ring_publication(&self, size: u32) {
        if let Some(trace) = &self.ring_publication {
            trace
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .reset(size);
        }
    }

    pub(crate) fn traces_ring_publication(&self) -> bool {
        self.ring_publication.is_some()
    }

    pub(crate) fn ring_packet_published_at(
        &self,
        size: u32,
        start: u32,
        words: u32,
        tail: u32,
    ) -> Option<f64> {
        let trace = self
            .ring_publication
            .as_ref()?
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if size != trace.size || tail != self.get(CP_RB_WPTR) {
            return None;
        }
        trace.packet_at(start, words, tail)
    }

    #[cfg(test)]
    pub(crate) fn enable_test_ring_publication(&mut self, size: u32) {
        self.ring_publication = Some(Arc::default());
        self.reset_ring_publication(size);
    }

    /// The float constant vectors written since the last call (bit n of word n / 64: vector
    /// n, vertex 0-255, pixel 256-511). One reader takes them (the renderer): with them it
    /// compares only what was written instead of every constant a draw reads
    pub fn take_constant_dirty(&self) -> [u64; 8] {
        std::array::from_fn(|index| {
            let word = &self.constant_dirty[index];
            // A write after a clean read stays pending. For a dirty word, take
            // the swap's value so it includes any writes since the load.
            if word.load(Ordering::Relaxed) == 0 {
                0
            } else {
                word.swap(0, Ordering::Acquire)
            }
        })
    }

    /// Mark the vectors touched by a register run after storing its values. The same
    /// mask tells the renderer whether the stage was written and which vectors to check.
    fn mark_constant_vectors(&self, first: u32, end: u32) {
        let last = FLOAT_CONSTANT_FIRST + 2 * FLOAT_CONSTANT_STAGE_WORDS;
        if first >= last || end <= FLOAT_CONSTANT_FIRST {
            return;
        }
        let from = (first.max(FLOAT_CONSTANT_FIRST) - FLOAT_CONSTANT_FIRST) / 4;
        let to = (end.min(last) - FLOAT_CONSTANT_FIRST).div_ceil(4);
        // One atomic OR per 64 vectors (a packet sets up to 256 vectors at once)
        let mut vector = from;
        while vector < to {
            let word = vector / 64;
            let until = to.min((word + 1) * 64);
            let count = until - vector;
            let mask = if count == 64 {
                u64::MAX
            } else {
                ((1u64 << count) - 1) << (vector % 64)
            };
            // Publish the register stores to the renderer taking this bit.
            self.constant_dirty[word as usize].fetch_or(mask, Ordering::Release);
            vector = until;
        }
    }

    /// Where a write of `register` is mirrored in memory: the scratch registers enabled in
    /// SCRATCH_UMSK go to SCRATCH_ADDR + 4 x index, whoever writes them (the command stream or
    /// the CPU: Beyond Good & Evil HD's interrupt handler clears scratch 0 by MMIO and the
    /// stream waits on its memory copy). The physical address, or None.
    pub fn scratch_mirror(&self, register: u32) -> Option<u32> {
        let index = register.wrapping_sub(SCRATCH_REG0);
        if index >= SCRATCH_REGISTER_COUNT || self.get(SCRATCH_UMSK) & (1 << index) == 0 {
            return None;
        }
        Some(self.get(SCRATCH_ADDR).wrapping_add(4 * index) & crate::bus::PHYSICAL_MASK & !3)
    }

    pub fn get(&self, register: u32) -> u32 {
        self.values
            .get(register as usize)
            .map_or(0, |value| value.load(Ordering::Relaxed))
    }

    /// A bounded view of the registers starting at `first`.
    #[inline]
    pub fn range(&self, first: u32, count: u32) -> RegisterRange<'_> {
        let start = (first as usize).min(self.values.len());
        let end = start.saturating_add(count as usize).min(self.values.len());
        RegisterRange(&self.values[start..end])
    }

    #[inline]
    pub fn block<const N: usize>(&self, first: u32) -> [u32; N] {
        self.range(first, N as u32)
            .read(0)
            .expect("register block in bounds")
    }

    /// CPU MMIO. Publish each coherency write separately: a concurrent PM4 or CPU
    /// write could change the other half of a base/size pair at any time.
    pub fn write_guest(&mut self, register: u32, value: u32) {
        self.write_pm4(register, value);
        if matches!(register, COHER_SIZE_HOST | COHER_BASE_HOST)
            || (register == TC_CNTL_STATUS && value & TC_L2_INVALIDATE != 0)
        {
            self.texture_mmio_epoch.fetch_add(1, Ordering::Release);
        }
    }

    /// Sample before checking texture bytes. A later MMIO flush invalidates that check.
    pub fn texture_mmio_epoch(&self) -> u64 {
        self.texture_mmio_epoch.load(Ordering::Acquire)
    }

    /// Both paths acknowledge interrupts. PM4 handles cache controls in packet order
    /// through the renderer instead of publishing an MMIO flush.
    pub(crate) fn write_pm4(&mut self, register: u32, value: u32) {
        self.set(register, value);
        if register == CP_INT_ACK {
            // An interrupt raised concurrently must retain its other status bits.
            self.values[CP_INT_STATUS as usize].fetch_and(!value, Ordering::Relaxed);
        }
    }

    pub(crate) fn raise_interrupt(&self, bits: u32) {
        self.values[CP_INT_STATUS as usize].fetch_or(bits, Ordering::Relaxed);
    }

    /// Update the register itself, including when restoring a recording.
    pub fn set(&mut self, register: u32, value: u32) {
        if (DISPLAY_FIRST..DISPLAY_END).contains(&register) {
            let mut display = self.display.lock().unwrap_or_else(|e| e.into_inner());
            let count = display.counts.entry(register).or_default();
            // Debugging (env FREY_LOG_DISPLAY): display register values as they change (not
            // the LUT data, see FREY_LOG_GAMMA)
            static LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let changed = count.0 == 0 || count.1 != value;
            if changed
                && *LOG.get_or_init(|| std::env::var("FREY_LOG_DISPLAY").is_ok())
                && !matches!(
                    register * 4,
                    crate::display::DC_LUT_PWL_DATA | crate::display::DC_LUT_30_COLOR
                )
            {
                eprintln!(
                    "display {:04X} = {value:08X} (write {})",
                    register * 4,
                    count.0 + 1
                );
            }
            *count = (count.0 + 1, value);
            display.gamma.write(register * 4, value);
        }
        if let Some(slot) = self.values.get(register as usize) {
            slot.store(value, Ordering::Relaxed);
        }
        if register.wrapping_sub(FLOAT_CONSTANT_FIRST) < 2 * FLOAT_CONSTANT_STAGE_WORDS {
            self.mark_constant_vectors(register, register + 1);
        }
    }

    /// Writes `values` to the registers from `first` on (`one_register`: all to `first`) in
    /// one go: for runs without registers that need more than the store (`set` logs display
    /// controller writes; the command processor handles scratch and interrupt registers).
    pub fn set_run(&mut self, first: u32, values: &[u32], one_register: bool) {
        if one_register {
            if let (Some(slot), Some(&last)) = (self.values.get(first as usize), values.last()) {
                slot.store(last, Ordering::Relaxed);
            }
            self.mark_constant_vectors(first, first + 1);
            return;
        }
        let start = first as usize;
        let end = (start + values.len()).min(self.values.len());
        if start < end {
            for (slot, &value) in self.values[start..end].iter().zip(values) {
                slot.store(value, Ordering::Relaxed);
            }
        }
        self.mark_constant_vectors(first, first + values.len() as u32);
    }

    /// `set_run` with the values as big-endian words in `bytes`: a packet's payload read in
    /// place from guest memory (`GpuBus::shared_registers`), with no copy of it in between.
    /// Takes `&self` because the bus lends the memory and the registers at once.
    pub fn set_run_be_bytes(&self, first: u32, bytes: &[u8], one_register: bool) {
        if one_register {
            let last = bytes
                .chunks_exact(4)
                .next_back()
                .map(|word| u32::from_be_bytes([word[0], word[1], word[2], word[3]]));
            if let (Some(slot), Some(last)) = (self.values.get(first as usize), last) {
                slot.store(last, Ordering::Relaxed);
            }
            self.mark_constant_vectors(first, first + 1);
            return;
        }
        let count = bytes.len() / 4;
        let start = first as usize;
        let end = (start + count).min(self.values.len());
        if start < end {
            let dst = &self.values[start..end];
            let src = &bytes[..(end - start) * 4];
            let mut dst_chunks = dst.chunks_exact(4);
            let mut src_chunks = src.chunks_exact(16);
            for (d, s) in dst_chunks.by_ref().zip(src_chunks.by_ref()) {
                d[0].store(
                    u32::from_be_bytes([s[0], s[1], s[2], s[3]]),
                    Ordering::Relaxed,
                );
                d[1].store(
                    u32::from_be_bytes([s[4], s[5], s[6], s[7]]),
                    Ordering::Relaxed,
                );
                d[2].store(
                    u32::from_be_bytes([s[8], s[9], s[10], s[11]]),
                    Ordering::Relaxed,
                );
                d[3].store(
                    u32::from_be_bytes([s[12], s[13], s[14], s[15]]),
                    Ordering::Relaxed,
                );
            }
            for (d, s) in dst_chunks
                .remainder()
                .iter()
                .zip(src_chunks.remainder().chunks_exact(4))
            {
                d.store(
                    u32::from_be_bytes([s[0], s[1], s[2], s[3]]),
                    Ordering::Relaxed,
                );
            }
        }
        self.mark_constant_vectors(first, first + count as u32);
    }

    /// Whether `set_run` may write `first..first + count` (no display controller register)
    pub fn plain_run(first: u32, count: u32) -> bool {
        let end = first.saturating_add(count);
        end <= DISPLAY_FIRST || first >= DISPLAY_END
    }

    /// The display controller state so far
    pub fn display(&self) -> Display {
        self.display
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// The gamma ramp
    pub fn gamma(&self) -> crate::display::GammaLut {
        self.display
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .gamma
            .clone()
    }

    /// The gamma ramp's change count (`GammaLut::generation`)
    pub fn gamma_generation(&self) -> u64 {
        self.display
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .gamma
            .generation
    }

    /// Every gamma-port write, including cursor changes that do not change the ramp.
    pub(crate) fn gamma_revision(&self) -> u64 {
        self.display
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .gamma
            .revision()
    }

    /// Restores the full indexed LUT state after a replay's ordinary register delta.
    pub(crate) fn restore_gamma(&mut self, gamma: crate::display::GammaLut) {
        self.display.lock().unwrap_or_else(|e| e.into_inner()).gamma = gamma;
    }
}

#[cfg(test)]
mod texture_mmio_tests {
    use super::*;

    #[test]
    fn only_direct_cpu_cache_controls_advance_the_shared_epoch() {
        let reader = Registers::default();
        let mut writer = reader.clone();
        writer.write_guest(CP_INT_CNTL, 1);
        writer.write_guest(TC_CNTL_STATUS, !TC_L2_INVALIDATE);
        writer.set(TC_CNTL_STATUS, TC_L2_INVALIDATE);
        assert_eq!(reader.texture_mmio_epoch(), 0);

        writer.write_guest(COHER_BASE_HOST, 0x1000);
        assert_eq!(reader.texture_mmio_epoch(), 1);
        writer.write_guest(COHER_SIZE_HOST, 0);
        assert_eq!(reader.texture_mmio_epoch(), 2);
        // Repeating the same register value can announce new CPU writes.
        writer.write_guest(TC_CNTL_STATUS, TC_L2_INVALIDATE);
        writer.write_guest(TC_CNTL_STATUS, TC_L2_INVALIDATE);
        assert_eq!(reader.texture_mmio_epoch(), 4);
    }
}

#[cfg(test)]
mod constant_dirty_tests {
    use super::*;

    #[test]
    fn big_endian_runs_use_complete_words_and_mark_only_their_destinations() {
        let registers = Registers::default();
        let first = FLOAT_CONSTANT_FIRST + FLOAT_CONSTANT_STAGE_WORDS - 1;
        let bytes = [0x12, 0x34, 0x56, 0x78, 0xAB, 0xCD, 0xEF, 0x01, 0xFF];

        registers.set_run_be_bytes(first, &bytes, true);
        assert_eq!(registers.get(first), 0xABCD_EF01);
        assert_eq!(registers.get(first + 1), 0);
        assert_eq!(
            registers.take_constant_dirty(),
            [0, 0, 0, 1 << 63, 0, 0, 0, 0]
        );

        registers.set_run_be_bytes(first, &bytes, false);
        assert_eq!(registers.get(first), 0x1234_5678);
        assert_eq!(registers.get(first + 1), 0xABCD_EF01);
        assert_eq!(
            registers.take_constant_dirty(),
            [0, 0, 0, 1 << 63, 1, 0, 0, 0]
        );
    }

    #[test]
    fn a_register_view_observes_mmio_changes_without_borrowing_the_bytes() {
        let reader = Registers::default();
        let mut writer = reader.clone();
        let start = REGISTER_COUNT as u32 - 4;
        let view = reader.range(start, 8);
        let before = view.read::<4>(0).unwrap();
        writer.set_run(start, &[1, 2, 3, 4], false);
        assert_eq!(before, [0; 4]);
        assert_eq!(view.read::<4>(0), Some([1, 2, 3, 4]));
        assert_eq!(view.read::<4>(1), None);
        let mut part = [0; 2];
        view.copy_into(1, &mut part);
        assert_eq!(part, [2, 3]);
    }

    #[test]
    fn concurrent_constant_writes_survive_a_dirty_mask_read() {
        let reader = Registers::default();
        let mut writer = reader.clone();
        let writes = std::thread::spawn(move || {
            for vector in 0..512 {
                writer.set(FLOAT_CONSTANT_FIRST + 4 * vector, 1);
            }
        });
        let mut seen = [0; 8];
        while !writes.is_finished() {
            for (word, (all, dirty)) in seen
                .iter_mut()
                .zip(reader.take_constant_dirty())
                .enumerate()
            {
                *all |= dirty;
                let mut bits = dirty;
                while bits != 0 {
                    let vector = word as u32 * 64 + bits.trailing_zeros();
                    assert_eq!(
                        reader.block::<4>(FLOAT_CONSTANT_FIRST + 4 * vector),
                        [1, 0, 0, 0]
                    );
                    bits &= bits - 1;
                }
            }
            std::thread::yield_now();
        }
        writes.join().unwrap();
        for (all, dirty) in seen.into_iter().zip(reader.take_constant_dirty()) {
            assert_eq!(all | dirty, u64::MAX);
        }
        assert_eq!(reader.take_constant_dirty(), [0; 8]);
    }

    #[test]
    fn runs_mark_exactly_their_vectors() {
        for (first, count) in [
            (0u32, 4u32),
            (3, 1),
            (5, 300),
            (250, 20),
            (0, 2048),
            (1020, 8),
        ] {
            let mut registers = Registers::default();
            registers.set_run(
                FLOAT_CONSTANT_FIRST + first,
                &vec![1; count as usize],
                false,
            );
            let dirty = registers.take_constant_dirty();
            for vector in 0..512u32 {
                let expected = vector * 4 + 4 > first && vector * 4 < first + count;
                let set = dirty[vector as usize / 64] >> (vector % 64) & 1 == 1;
                assert_eq!(set, expected, "run {first}+{count}, vector {vector}");
            }
            assert_eq!(registers.take_constant_dirty(), [0; 8]);
        }
    }
}
