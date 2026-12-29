// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Mapped upload memory and its allocation cursor belong to one submission slot.
//! Alignment comes from the Vulkan device limits queried by `Device`. The renderer resets
//! the cursor only after that slot's fence has signaled. Only the recording slot is writable
//! by the CPU, and callers write exclusively within their current reservations.

use std::mem::MaybeUninit;

use ash::vk;
use frey_gpu::registers::RegisterRange;

use crate::context::{Buffer, Context};

/// Upload memory per submission.
pub(crate) const UPLOAD_BYTES: u64 = 64 << 20;

#[derive(Default)]
pub(crate) struct UploadBuffer {
    buffer: Buffer,
    used: u64,
    alignment: u64,
}

impl UploadBuffer {
    pub(crate) fn new(context: &Context) -> Result<Self, String> {
        let buffer = context
            .buffer(
                UPLOAD_BYTES,
                vk::BufferUsageFlags::UNIFORM_BUFFER
                    | vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::INDEX_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC,
                true,
            )
            .map_err(|error| error.to_string())?;
        Ok(Self {
            buffer,
            used: 0,
            alignment: context.device.upload_alignment,
        })
    }

    pub(crate) fn handle(&self) -> vk::Buffer {
        self.buffer.buffer
    }

    pub(crate) fn mapped(&self) -> Option<*mut u8> {
        self.buffer.mapped
    }

    pub(crate) fn used(&self) -> u64 {
        self.used
    }

    /// Advances by the bytes written while leaving room for the whole binding range.
    /// A rejected reservation leaves the cursor untouched.
    pub(crate) fn try_reserve(&mut self, advance: u64, tail: u64) -> Option<u64> {
        let start = self.used;
        if start.checked_add(advance.max(tail))? > self.buffer.size {
            return None;
        }
        self.used = (start + advance).checked_next_multiple_of(self.alignment)?;
        Some(start)
    }

    fn writable(&mut self, offset: u64, size: usize) -> &mut [MaybeUninit<u8>] {
        assert!(offset <= self.buffer.size && size as u64 <= self.buffer.size - offset);
        let mapped = self.mapped().expect("mapped upload buffer");
        // SAFETY: the recording slot owns this bounded reservation. Its
        // mapped bytes need not have been written before.
        unsafe { std::slice::from_raw_parts_mut(mapped.add(offset as usize).cast(), size) }
    }

    pub(crate) fn write(&mut self, offset: u64, bytes: &[u8]) {
        self.writable(offset, bytes.len())
            .write_copy_of_slice(bytes);
    }

    /// Each register can change concurrently. Read it once and give the
    /// upload and the reuse check identical bits, including NaN payloads.
    pub(crate) fn write_constant_run(
        &mut self,
        offset: u64,
        registers: RegisterRange<'_>,
        start: usize,
        mirror: &mut [u32],
    ) {
        let dst = self.writable(offset, std::mem::size_of_val(mirror));
        let (vectors, rest) = mirror.as_chunks_mut::<4>();
        assert!(rest.is_empty());
        let (targets, _) = dst.as_chunks_mut::<16>();
        for (i, (saved, target)) in vectors.iter_mut().zip(targets).enumerate() {
            let value = registers.read::<4>(start + 4 * i).expect("constant vector");
            *saved = value;
            target.write_copy_of_slice(value.map(u32::to_ne_bytes).as_flattened());
        }
    }

    pub(crate) fn zero(&mut self, offset: u64, size: usize) {
        self.writable(offset, size).fill(MaybeUninit::new(0));
    }

    /// Reads a reserved region after the submission that wrote it has finished.
    /// The caller must have waited for that submission and still hold the slot.
    pub(crate) unsafe fn read_completed(&self, offset: u64, bytes: usize) -> &[u8] {
        assert!(offset <= self.used && bytes as u64 <= self.used - offset);
        let mapped = self.mapped().expect("mapped upload buffer");
        // SAFETY: the fence covers the GPU writes, and the slot owns these bytes.
        unsafe { std::slice::from_raw_parts(mapped.add(offset as usize), bytes) }
    }

    pub(crate) fn reset(&mut self) {
        self.used = 0;
    }

    pub(crate) fn destroy(self, context: &Context) {
        context.destroy_buffer(&self.buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_runs_preserve_bits_and_gaps_in_both_copies() {
        const UNTOUCHED: u32 = 0xDEAD_BEEF;
        let mut regs = frey_gpu::registers::Registers::default();
        let words = [0x7FC1_2345, 0x8000_0000, 0xFF80_0000, 1, 5, 6, 7, 8];
        regs.set_run(4, &words, false);
        // The pixel stage reserves a header ahead of its constant vectors.
        let mut mapped = [UNTOUCHED; 20];
        let mut mirror = [UNTOUCHED; 16];
        let mut upload = UploadBuffer {
            buffer: Buffer {
                size: std::mem::size_of_val(&mapped) as u64,
                mapped: Some(mapped.as_mut_ptr().cast()),
                ..Buffer::default()
            },
            alignment: 16,
            used: 0,
        };
        assert_eq!(upload.try_reserve(80, 80), Some(0));
        upload.write_constant_run(32, regs.range(0, 16), 4, &mut mirror[4..12]);
        let mut expected = [UNTOUCHED; 16];
        expected[4..12].copy_from_slice(&words);
        assert_eq!(mapped[..4], [UNTOUCHED; 4]);
        assert_eq!(mapped[4..], expected);
        assert_eq!(mirror, expected);

        regs.set(9, 0x7FA5_4321);
        upload.write_constant_run(48, regs.range(0, 16), 8, &mut mirror[8..12]);
        expected[9] = 0x7FA5_4321;
        assert_eq!(mapped[4..], expected);
        assert_eq!(mirror, expected);
    }

    #[test]
    fn binding_tails_and_full_slots_preserve_existing_offsets() {
        let mut upload = UploadBuffer {
            buffer: Buffer {
                size: 1024,
                ..Buffer::default()
            },
            used: 0,
            alignment: 256,
        };
        assert_eq!(upload.try_reserve(16, 768), Some(0));
        assert_eq!(upload.try_reserve(384, 800), None);
        assert_eq!(upload.try_reserve(u64::MAX, 0), None);
        assert_eq!(upload.try_reserve(256, 768), Some(256));
        assert_eq!(upload.try_reserve(512, 0), Some(512));
        assert_eq!(upload.try_reserve(1, 0), None);
        upload.reset();
        assert_eq!(upload.try_reserve(1, 0), Some(0));
    }
}
