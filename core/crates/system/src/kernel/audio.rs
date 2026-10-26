//! XMA decoder contexts (the Xbox 360 audio decoder hardware) — silent for now.
//!
//! A context is a 64-byte block in physical memory the hardware reads; titles drive it through
//! the XMA* kernel functions. Until the audio stage (Obsidian "Frey/03 План этапов", stage 8)
//! nothing is decoded: contexts are allocated, their buffers recorded, no output is produced.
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
    /// Output offsets: write stays equal to read while nothing is decoded (silence)
    pub output_read_offset: u32,
}

impl XmaContext {
    /// The silent decoder: an enabled context consumes its valid input buffers at once and
    /// produces no output, so title streaming keeps going without sound.
    pub fn consume(&mut self) {
        if self.enabled {
            self.input_valid = [false; 2];
        }
    }
}

#[derive(Default)]
pub struct Audio {
    pub contexts: HashMap<u32, XmaContext>,
    /// Render driver clients: driver handle → index of their system thread
    pub render_clients: HashMap<u32, usize>,
}
