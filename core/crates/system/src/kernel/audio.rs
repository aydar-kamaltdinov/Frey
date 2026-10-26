//! XMA decoder contexts (the Xbox 360 audio decoder hardware) — silent for now.
//!
//! A context is a 64-byte block in physical memory the hardware reads; titles drive it through
//! the XMA* kernel functions. Until the audio stage (Obsidian "Frey/03 План этапов", stage 8)
//! nothing is decoded, but the decoder runs: an enabled context with valid input and a valid
//! output buffer consumes its input and fills the output ring with silence up to the read
//! offset, then marks the output buffer not valid (full) — NFS MW's race loader waits for
//! output (825E1E14: write offset × 256 bytes; output not valid = the whole 6144-byte ring).
//! The context layout is not documented in a source we hold; every field we touch is kept here,
//! on the host side.

use std::collections::HashMap;

/// Size and alignment of one hardware context
pub const CONTEXT_SIZE: u32 = 0x40;

#[derive(Clone, Copy, Debug, Default)]
pub struct XmaContext {
    pub enabled: bool,
    /// Input buffers (address, size argument) and whether each is valid (not consumed yet)
    pub input: [(u32, u32); 2],
    pub input_valid: [bool; 2],
    pub input_read_offset: u32,
    pub output_valid: bool,
    /// Output ring (XMA_CONTEXT_INIT +20, +24): address and size in 256-byte blocks
    pub output_buffer: u32,
    pub output_blocks: u32,
    /// Output offsets in 256-byte blocks
    pub output_read_offset: u32,
    pub output_write_offset: u32,
    /// Output blocks the consumed input still makes (`consume`)
    pub pending_blocks: u32,
}

/// Bytes of an output block (offsets count blocks)
pub const OUTPUT_BLOCK_BYTES: u32 = 256;
/// Output blocks one input packet makes: 32 KB of 16-bit samples from 2 KB of XMA (its
/// compression is of that order; an estimate, the decoder being silent). 8 KB was too little:
/// NFS MW's race loader (825E1DF0) waits for a portion of samples before it feeds more
/// packets, and two packets did not make one.
pub const BLOCKS_PER_PACKET: u32 = 128;

impl XmaContext {
    /// The silent decoder: valid input packets are consumed at once, each granting
    /// `BLOCKS_PER_PACKET` blocks of output; while the output ring is valid the granted blocks
    /// are written as silence into its free space (from the write offset up to the read
    /// offset), and a ring filled up becomes not valid until the title frees it. A stream ends
    /// when its input and grant run out, as a real one does.
    /// Returns the byte ranges to clear (address, length).
    pub fn consume(&mut self) -> Vec<(u32, u32)> {
        let mut silence = Vec::new();
        if !self.enabled {
            return silence;
        }
        for (valid, &(_, packets)) in self.input_valid.iter_mut().zip(&self.input) {
            if *valid {
                *valid = false;
                self.pending_blocks += packets.max(1) * BLOCKS_PER_PACKET;
            }
        }
        if !self.output_valid || self.output_blocks == 0 || self.output_buffer == 0 {
            return silence;
        }
        let blocks = self.output_blocks;
        let free = (self.output_read_offset + blocks - self.output_write_offset - 1) % blocks + 1;
        let count = free.min(self.pending_blocks);
        let mut at = self.output_write_offset % blocks;
        for _ in 0..count {
            silence.push((self.output_buffer + at * OUTPUT_BLOCK_BYTES, OUTPUT_BLOCK_BYTES));
            at = (at + 1) % blocks;
        }
        self.pending_blocks -= count;
        self.output_write_offset = at;
        if count == free {
            self.output_valid = false;
        }
        silence
    }
}

#[derive(Default)]
pub struct Audio {
    pub contexts: crate::address_map::AddressMap<XmaContext>,
    /// Render driver clients: driver handle → index of their system thread
    pub render_clients: HashMap<u32, usize>,
    /// Per render client (its client block): when its next frame is due (FILETIME)
    pub frame_deadlines: crate::address_map::AddressMap<u64>,
}
