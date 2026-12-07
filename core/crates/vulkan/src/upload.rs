// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Mapped upload memory and its allocation cursor belong to one submission slot.
//! Alignment comes from the Vulkan device limits queried by `Device`. The renderer resets
//! the cursor only after that slot's fence has signaled. Only the recording slot is writable
//! by the CPU, and callers write exclusively within their current reservations.

use ash::vk;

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

    pub(crate) fn write(&mut self, offset: u64, bytes: &[u8]) {
        assert!(offset <= self.buffer.size && bytes.len() as u64 <= self.buffer.size - offset);
        let mapped = self.mapped().expect("mapped upload buffer");
        // SAFETY: the bounds above cover the copy. The recording slot owns the reservation.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.add(offset as usize), bytes.len())
        };
    }

    pub(crate) fn zero(&mut self, offset: u64, size: usize) {
        assert!(offset <= self.buffer.size && size as u64 <= self.buffer.size - offset);
        let mapped = self.mapped().expect("mapped upload buffer");
        // SAFETY: the bounds above cover the write. The recording slot owns the reservation.
        unsafe { mapped.add(offset as usize).write_bytes(0, size) };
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
