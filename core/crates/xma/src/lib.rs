// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XMA decoding: FFmpeg's XMA2 decoder (WMA Pro inside) behind a small C shim
//! (`shim/xma_shim.c`), one decoder per XMA stream of 1 or 2 channels.

use std::ffi::c_void;

/// Bytes of one XMA packet
pub const PACKET_BYTES: usize = 2048;
/// Floats one packet decodes to at most: up to 64 frames of 512 samples, 2 channels
const PACKET_OUTPUT_CAPACITY: usize = 64 * 512 * 2;

extern "C" {
    fn frey_xma_open(channels: i32, sample_rate: i32) -> *mut c_void;
    fn frey_xma_decode(
        xma: *mut c_void,
        data: *const u8,
        size: i32,
        out: *mut f32,
        capacity: i32,
    ) -> i32;
    fn frey_xma_drain(xma: *mut c_void, out: *mut f32, capacity: i32) -> i32;
    fn frey_xma_send(xma: *mut c_void, data: *const u8, size: i32) -> i32;
    fn frey_xma_receive(xma: *mut c_void, out: *mut f32, capacity: i32) -> i32;
    fn frey_xma_flush(xma: *mut c_void);
    fn frey_xma_close(xma: *mut c_void);
}

/// One XMA stream's decoder
pub struct Decoder {
    handle: *mut c_void,
    pub channels: u32,
    output: Vec<f32>,
}

// SAFETY: the FFmpeg context is used by one thread at a time (through &mut self)
unsafe impl Send for Decoder {}

impl Decoder {
    pub fn new(channels: u32, sample_rate: u32) -> Option<Self> {
        // SAFETY: plain values in, a handle or null out
        let handle = unsafe { frey_xma_open(channels as i32, sample_rate as i32) };
        (!handle.is_null()).then(|| Self {
            handle,
            channels,
            output: vec![0.0; PACKET_OUTPUT_CAPACITY],
        })
    }

    /// Decodes one packet; the interleaved samples it completed (possibly none: frames span
    /// packets), or an error code.
    pub fn decode(&mut self, packet: &[u8]) -> Result<&[f32], i32> {
        // SAFETY: the packet and output slices are valid for the lengths given
        let written = unsafe {
            frey_xma_decode(
                self.handle,
                packet.as_ptr(),
                packet.len() as i32,
                self.output.as_mut_ptr(),
                self.output.len() as i32,
            )
        };
        if written < 0 {
            return Err(written);
        }
        let count = (written as usize).min(self.output.len());
        Ok(&self.output[..count])
    }
}

impl Decoder {
    /// The end of the stream: the samples the decoder still holds (the last frame's overlap),
    /// then it is ready for a new stream
    pub fn drain(&mut self) -> Result<&[f32], i32> {
        // SAFETY: the output slice is valid for its length
        let written = unsafe {
            frey_xma_drain(
                self.handle,
                self.output.as_mut_ptr(),
                self.output.len() as i32,
            )
        };
        if written < 0 {
            return Err(written);
        }
        let count = (written as usize).min(self.output.len());
        Ok(&self.output[..count])
    }
}

/// Frame by frame decoding: a packet is sent once, its frames are received one at a time and
/// each is decoded only then, so the stream is consumed exactly up to the frames taken (the
/// console's decoder stops when its output ring is full).
impl Decoder {
    /// Hands the decoder the next packet; an error code if it cannot take it
    pub fn send(&mut self, packet: &[u8]) -> Result<(), i32> {
        // SAFETY: the packet slice is valid for its length
        let result = unsafe { frey_xma_send(self.handle, packet.as_ptr(), packet.len() as i32) };
        if result < 0 {
            return Err(result);
        }
        Ok(())
    }

    /// The next frame's interleaved samples (512 a channel); empty when another packet is
    /// needed first
    pub fn receive(&mut self) -> Result<&[f32], i32> {
        // SAFETY: the output slice is valid for its length
        let written = unsafe {
            frey_xma_receive(
                self.handle,
                self.output.as_mut_ptr(),
                self.output.len() as i32,
            )
        };
        if written < 0 {
            return Err(written);
        }
        let count = (written as usize).min(self.output.len());
        Ok(&self.output[..count])
    }

    /// The first `count` samples of the frame `receive` last gave (its return borrows the
    /// decoder; a caller that needs the decoder's owner in between asks again by length)
    pub fn last_frame(&self, count: usize) -> &[f32] {
        &self.output[..count.min(self.output.len())]
    }

    /// Forgets the stream decoded so far: the next packet starts a new one
    pub fn flush(&mut self) {
        // SAFETY: the handle is valid while self lives
        unsafe { frey_xma_flush(self.handle) };
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: the handle came from frey_xma_open and is closed once
        unsafe { frey_xma_close(self.handle) };
    }
}
