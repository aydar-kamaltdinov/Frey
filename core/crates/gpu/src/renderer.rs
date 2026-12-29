// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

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

/// Debugging (env FREY_EXTENTS_DUMP=<frame>): `EVENT_WRITE_EXT` and predicated tiling logged
/// for that frame and the next (the command processor's and the renderer's frame counts may
/// differ by one): draws, bin registers, events, and the extents written
pub fn extents_dump(frame: u64) -> bool {
    static FROM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    FROM.get_or_init(|| {
        std::env::var("FREY_EXTENTS_DUMP")
            .ok()
            .and_then(|v| v.parse().ok())
    })
    .is_some_and(|from| (from..=from + 1).contains(&frame))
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

/// Whether shader loads, translations and Vulkan pipeline creation share a trace.
pub fn pipeline_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = std::env::var("FREY_PIPELINE_TRACE").is_ok_and(|value| value == "1");
        if enabled {
            crate::freeze_journal::seconds();
        }
        enabled
    })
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

/// Cumulative rendering counters from completed submissions.
#[derive(Clone, Copy)]
pub struct RendererWork {
    /// Sum of device timestamp intervals, if available. Intervals may overlap or include waits.
    pub device_elapsed_ns: Option<u64>,
    /// Host elapsed time waiting for the recording thread to submit commands.
    pub submission_wait_ns: u64,
    /// Host elapsed time waiting for submitted work to signal its fence.
    pub fence_wait_ns: u64,
}

/// The guest swap that supplied a completed front-buffer copy, with its pixel dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameInfo {
    pub sequence: u64,
    pub width: u32,
    pub height: u32,
}

/// One terminal error per renderer. This may run on the command recording thread.
pub type FailureHandler = Box<dyn FnOnce(String) + Send>;

/// Terminal result of `Renderer::complete_work`. The failure handler stops the session.
pub const FAILED_TICKET: u64 = u64::MAX;

pub trait Renderer: Send {
    /// Report a terminal failure even if the guest is blocked waiting for GPU memory.
    fn on_failure(&mut self, _handler: FailureHandler) {}

    /// Executes `draw`; an error names why it was dropped (reported once per reason).
    fn draw(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String>;

    /// Raw single-word PM4 VIZ_QUERY packet.
    fn viz_query(&mut self, _word: u32) {}

    /// DRAW_INDX with a nonzero visibility word preceding the initiator.
    fn draw_viz(&mut self, bus: &mut dyn GpuBus, draw: &Draw, _word: u32) -> Result<(), String> {
        self.draw(bus, draw)
    }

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

    /// After accepting a ZPASS_DONE event, the ticket that publishes its counters.
    /// Zero when the answer was written immediately.
    fn sample_ticket(&self) -> u64 {
        self.work_recorded()
    }

    /// Whether this renderer captures screen extents for `EVENT_WRITE_EXT`. When false, the
    /// command processor skips the per-draw lookahead scan.
    fn captures_extents(&self) -> bool {
        false
    }

    /// The next draw's screen extents will be asked for (an `EVENT_WRITE_EXT` follows it
    /// before the next draw): the renderer captures what it needs to compute them
    /// (`extents_event`). Renderers that cannot leave the whole-surface answer standing.
    fn capture_extents_of_next_draw(&mut self) {}

    /// `EVENT_WRITE_EXT`: the extents of the draws captured since the last event belong at
    /// `address` (the command processor has written the whole surface there meanwhile)
    fn extents_event(&mut self, _bus: &mut dyn GpuBus, _address: u32) {}

    /// The title is about to read the extents (an interrupt follows: D3D's predicated tiling
    /// turns them into bin masks on the CPU while the GPU waits): the renderer finishes the
    /// captured draws and writes their extents where `extents_event` named
    fn write_extents(&mut self, _bus: &mut dyn GpuBus) {}

    /// A guest CPU access touched a page protected by `GpuBus::protect_gpu_read` at `physical`:
    /// materialize any GPU-resident resolve output covering `physical` into guest RAM and lift
    /// its read protection before the CPU access completes.
    fn materialize_gpu_read(&mut self, _bus: &mut dyn GpuBus, _physical: u32) {}

    /// An asynchronous guest CPU access is parked waiting for `PAGE_GPU_READ` to clear on the
    /// page containing `physical`. Ensures the readback copy is submitted to the GPU without
    /// stalling command-ring recording while earlier draws are still in flight.
    fn request_gpu_read(&mut self, bus: &mut dyn GpuBus, physical: u32) {
        self.materialize_gpu_read(bus, physical);
    }

    /// The title empties the GPU's caches of `bytes` bytes at `physical`: draws from here on
    /// see what the CPU stored there. A console draw may miss such a store before this.
    fn caches_invalidated(&mut self, _physical: u32, _bytes: u32) {}

    /// The title empties the whole texture cache.
    fn texture_cache_invalidated(&mut self) {}

    /// An incomplete COHER write has no reliable range. Discard earlier checks
    /// without treating this as evidence that the title flushed any texture.
    fn forget_texture_flushes(&mut self) {}

    /// The command processor has nothing more to do for now: results the title may poll for
    /// (`sample_count`) are completed and written.
    fn idle(&mut self, _bus: &mut dyn GpuBus) {}

    /// Results the title may poll for are still on the GPU (`idle` delivers them once done):
    /// the command processor's thread looks again soon instead of sleeping until new packets.
    fn results_pending(&self) -> bool {
        false
    }

    /// Ask for an unpark of the current command processor when the next
    /// submitted result can be checked. False requests the polling fallback.
    fn arm_result_wake(&mut self) -> bool {
        false
    }

    /// Monotonic ticket of the latest memory export. Unlike protected resolves, its
    /// destination is unknown until the GPU finishes, so a reader cannot trap on it.
    fn exports_recorded(&self) -> u64 {
        0
    }

    /// Includes other guest-visible work (e.g. sample counts) in the same ticket sequence.
    /// Private work can remain queued if all later accesses are ordered against it.
    fn work_recorded(&self) -> u64 {
        self.exports_recorded()
    }

    /// The ticket up to which the GPU is done, without waiting. What that work leaves in
    /// memory for the title (exports, sample counts) is there when this returns.
    /// `FAILED_TICKET` cancels outstanding work without signalling its fences.
    fn complete_work(&mut self, _bus: &mut dyn GpuBus) -> u64 {
        0
    }

    /// The title may be waiting for `ticket`: work not sent yet goes to the GPU, at once or
    /// (`now` false) only if the GPU has nothing else to do.
    fn submit_work(&mut self, _ticket: u64, _now: bool) {}

    /// Waits until the GPU is done with `ticket`
    fn finish_work(&mut self, _ticket: u64) {}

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

    /// Copies the latest completed front buffer, reusing `rgba` without waiting for the GPU.
    /// If `after` is set, returns only a picture from a newer guest swap.
    fn latest_frame_after(
        &mut self,
        _after: Option<u64>,
        _rgba: &mut Vec<u8>,
    ) -> Option<FrameInfo> {
        None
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

    /// A snapshot for measuring work between two points, without waiting for more results.
    fn completed_work(&self) -> Option<RendererWork> {
        None
    }

    /// Statistics for reports
    fn report(&self) -> String {
        String::new()
    }
}
