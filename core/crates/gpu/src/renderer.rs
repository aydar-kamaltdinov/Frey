//! What the command processor hands a renderer: every draw packet with the shaders loaded at
//! the time; the registers and memory through the bus. Renderers live outside this crate
//! (`frey-vulkan`); without one, draws are counted and dropped.

use crate::bus::GpuBus;

/// One draw packet.
pub struct Draw<'a> {
    pub opcode: u8,
    /// VGT_DRAW_INITIATOR: primitive type 0-5, source select 6-7, index size 11, count 16-31
    pub initiator: u32,
    /// The packet's other words: DRAW_INDX index base and size; DRAW_INDX_2 inline indices
    pub payload: &'a [u32],
    pub vertex_shader: &'a [u32],
    pub pixel_shader: &'a [u32],
    /// `shader_hash` of the two
    pub vertex_hash: u64,
    pub pixel_hash: u64,
}

/// The hash of shader words that names shaders (dumps, debugging switches) and keys caches
pub fn shader_hash(words: &[u32]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    // A slice hashes as the Vec it was copied into did (length, then the words): the same
    // names as ever, without a copy of the shader for every draw
    words.hash(&mut hasher);
    hasher.finish()
}

impl Draw<'_> {
    pub fn primitive(&self) -> u32 {
        self.initiator & 0x3F
    }

    pub fn source_select(&self) -> u32 {
        (self.initiator >> 6) & 0x3
    }

    pub fn count(&self) -> u32 {
        self.initiator >> 16
    }

    /// 32-bit indices (else 16-bit)
    pub fn index_32(&self) -> bool {
        self.initiator & (1 << 11) != 0
    }
}

pub trait Renderer: Send {
    /// Executes `draw`; an error names why it was dropped (reported once per reason).
    fn draw(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String>;

    /// The end of a frame (VdSwap marker): finish pending GPU work. `front_buffer` is the
    /// address of the front buffer image (from VdSwap's fetch constant), which the renderer
    /// keeps for `latest_frame`.
    fn frame_end(&mut self, _bus: &mut dyn GpuBus, _front_buffer: u32) {}

    /// ZPASS_DONE: the number of samples that passed depth and stencil tests so far, to be
    /// written to `address` (`SAMPLE_COUNT_ENTRIES` entries) once the GPU counted them. False
    /// when the renderer does not count (the command processor approximates instead).
    fn sample_count(&mut self, _bus: &mut dyn GpuBus, _address: u32) -> bool {
        false
    }

    /// The command processor has nothing more to do for now: results the title may poll for
    /// (`sample_count`) are completed and written.
    fn idle(&mut self, _bus: &mut dyn GpuBus) {}

    /// Results the title may poll for are still on the GPU (`idle` delivers them once done):
    /// the command processor's thread looks again soon instead of sleeping until new packets.
    fn results_pending(&self) -> bool {
        false
    }

    /// Waits until the GPU finished everything submitted (before reading results now, as a
    /// last screenshot): frames are otherwise shown once their submission finished.
    fn finish(&mut self) {}

    /// Asks for a RenderDoc capture of the next whole frame; false when RenderDoc is not in
    /// the process.
    fn request_capture(&mut self) -> bool {
        false
    }

    /// The front buffer of the last finished frame as RGBA8 (no GPU wait here).
    fn latest_frame(&mut self) -> Option<(u32, u32, Vec<u8>)> {
        None
    }

    /// `latest_frame` into `rgba`, reusing its allocation (a frame each shown picture: a
    /// fresh multi-megabyte vector each time costs page faults on Android); width and height.
    fn latest_frame_into(&mut self, rgba: &mut Vec<u8>) -> Option<(u32, u32)> {
        let (width, height, frame) = self.latest_frame()?;
        *rgba = frame;
        Some((width, height))
    }

    /// The image a resolve wrote at `address` as RGBA8 (debug captures), if there is one.
    fn capture(&mut self, _address: u32) -> Option<(u32, u32, Vec<u8>)> {
        None
    }

    /// Every resolve output kept: (address, width, height, RGBA8) — debugging.
    fn resolved_images(&mut self) -> Vec<(u32, u32, u32, Vec<u8>)> {
        Vec::new()
    }

    /// Debug lines (draw descriptions)
    fn log_lines(&self) -> Vec<String> {
        Vec::new()
    }

    /// Statistics for reports
    fn report(&self) -> String {
        String::new()
    }
}
