// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Screen extents for `EVENT_WRITE_EXT` (D3D's predicated tiling on Xenos).
//!
//! Xenos accumulates the screen rectangle (and depth range) of what it rasterizes, and
//! `EVENT_WRITE_EXT` writes it to memory: six 16-bit values, min x, max x, min y, max y,
//! min z, max z. Fable II puts one after every draw of its full-screen depth pass, then raises
//! an interrupt: D3D's handler turns each draw's extents into the bin mask of the bands it
//! touches and writes the masks into the later passes' command buffers while the GPU waits. A
//! later band then skips the draws outside it (a predicate test), instead of playing them all
//! again.
//!
//! Here: the draws an `EVENT_WRITE_EXT` follows are drawn with transform feedback on
//! (`VK_EXT_transform_feedback`): their vertex shaders' positions go to `positions` (the
//! translator declares the position output for it, `shader::POSITION_CAPTURE_BUFFER`), and the
//! bytes written to `counters`. At the interrupt the submission is finished and every event's
//! extents are computed from its draws' positions and written where the event named
//! (`write`). The rectangle is the vertices' bounding box in the window: never smaller than
//! what is rasterized (a draw is never left out of a band it touches); a vertex at or behind
//! the eye (w <= 0) gives the whole surface, as before.
//!
//! Without the extension the command processor's whole-surface answer stands (every draw in
//! every band, the band's scissor keeping it there).

use ash::vk;

/// Bytes of captured positions (one vec4 a vertex): Fable II's depth pass draws about
/// 100 000 vertices; past the room, draws are not captured and their events keep the whole
/// surface (counted, `overflows`)
pub(crate) const POSITION_BYTES: u64 = 16 << 20;
/// Captures between two interrupts (one counter each)
const CAPTURES: u32 = 4096;
/// Bytes of one transform feedback counter
const COUNTER_BYTES: u64 = 4;
/// `shader::POSITION_CAPTURE_STRIDE`
const VERTEX_BYTES: u64 = crate::shader::POSITION_CAPTURE_STRIDE as u64;
/// Vertices transform feedback writes a primitive of a strip or fan can repeat: at most
/// three a primitive, as many primitives as indices
const CAPTURED_PER_INDEX: u64 = 3;
/// The whole surface (`EVENT_WRITE_EXT`'s largest values)
pub(crate) const WHOLE_SURFACE: [u16; 6] = [0, MAX_COORDINATE, 0, MAX_COORDINATE, 0, MAX_DEPTH];
/// The largest window coordinate the extents hold
const MAX_COORDINATE: u16 = 8191;
/// Depth in 16 bits
const MAX_DEPTH: u16 = 0xFFFF;

/// Debugging (FREY_EXTENTS_NO_XFB=1): the wait at the interrupt without any capture (no
/// captured shader variant, no transform feedback; the whole surface is written), to tell the
/// wait's cost from the capture's
static NO_XFB: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("FREY_EXTENTS_NO_XFB").is_ok_and(|v| v == "1"));

/// Where one draw's positions went and how to put them in the window
#[derive(Clone, Copy)]
struct Capture {
    offset: u64,
    size: u64,
    counter: u32,
    viewport: vk::Viewport,
    /// The window offset (EDRAM = screen + offset) and the resolution scale of the draw's target
    window: (i32, i32),
    scale: u32,
}

/// What the recording thread binds around a captured draw
#[derive(Clone, Copy)]
pub(crate) struct CaptureOp {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub size: u64,
    pub counters: vk::Buffer,
    pub counter_offset: u64,
}

pub(crate) struct Extents {
    positions: crate::context::Buffer,
    counters: crate::context::Buffer,
    next_offset: u64,
    next_counter: u32,
    /// Set by `capture_next_draw`, taken by the next draw (`capture`)
    armed: bool,
    /// Captured since the last event
    pending: Vec<Capture>,
    /// Events not written yet: the address and its draws
    events: Vec<(u32, Vec<Capture>)>,
    /// Report: draws captured, events written, events left whole (overflow, or a vertex
    /// behind the eye), draws not captured for lack of room
    pub captured: u64,
    pub written: u64,
    pub whole: u64,
    pub overflows: u64,
    /// Captured draws whose counter said no vertex was written (whole surface)
    pub uncaptured: u64,
}

impl Extents {
    pub(crate) fn new(context: &crate::context::Context) -> Result<Self, vk::Result> {
        let usage = vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT;
        let positions = context.buffer(POSITION_BYTES, usage, true)?;
        let counters = context.buffer(
            u64::from(CAPTURES) * COUNTER_BYTES,
            vk::BufferUsageFlags::TRANSFORM_FEEDBACK_COUNTER_BUFFER_EXT,
            true,
        )?;
        Ok(Self {
            positions,
            counters,
            next_offset: 0,
            next_counter: 0,
            armed: false,
            pending: Vec::new(),
            events: Vec::new(),
            captured: 0,
            written: 0,
            whole: 0,
            overflows: 0,
            uncaptured: 0,
        })
    }

    /// The next draw's extents will be asked for
    pub(crate) fn capture_next_draw(&mut self) {
        self.armed = true;
    }

    /// The draw is done: a capture it did not take is dropped
    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }

    /// The draw being prepared is to be captured (its vertex shader is the captured variant)
    pub(crate) fn armed(&self) -> bool {
        self.armed && !*NO_XFB
    }

    /// Consumes an armed capture without transform feedback, marking its event as whole surface
    /// (e.g. hardware-tessellated patches whose output vertex count is unbounded by `indices`).
    pub(crate) fn mark_whole(&mut self) {
        if std::mem::take(&mut self.armed) {
            self.pending.push(Capture {
                offset: u64::MAX,
                size: 0,
                counter: 0,
                viewport: vk::Viewport::default(),
                window: (0, 0),
                scale: 1,
            });
        }
    }

    /// A draw of `indices` indices with `viewport`: where its positions go when it is to be
    /// captured (None: not armed, zero indices, or no room left)
    pub(crate) fn capture(
        &mut self,
        indices: u32,
        viewport: vk::Viewport,
        window: (i32, i32),
        scale: u32,
    ) -> Option<CaptureOp> {
        if !std::mem::take(&mut self.armed) {
            return None;
        }
        // Vulkan VUID-vkCmdBindTransformFeedbackBuffersEXT-pSizes-02362 forbids size == 0.
        if indices == 0 {
            return None;
        }
        let size = u64::from(indices) * CAPTURED_PER_INDEX * VERTEX_BYTES;
        if *NO_XFB {
            self.pending.push(Capture {
                offset: u64::MAX,
                size: 0,
                counter: 0,
                viewport,
                window,
                scale,
            });
            return None;
        }
        if self.next_offset + size > POSITION_BYTES || self.next_counter >= CAPTURES {
            self.overflows += 1;
            // Its event must not come out smaller than the draw: marked whole
            self.pending.push(Capture {
                offset: u64::MAX,
                size: 0,
                counter: 0,
                viewport,
                window,
                scale,
            });
            return None;
        }
        let capture = Capture {
            offset: self.next_offset,
            size,
            counter: self.next_counter,
            viewport,
            window,
            scale,
        };
        let counter_offset = u64::from(capture.counter) * COUNTER_BYTES;
        // Zero this draw's counter slot before recording so a skipped draw (e.g. failed pipeline)
        // deterministically reads 0 instead of stale/uninitialized memory.
        // SAFETY: `counter_offset + 4 <= CAPTURES * COUNTER_BYTES`, mapped host-coherent memory,
        // and no GPU submission reads/writes this slot before `capture` is submitted.
        unsafe {
            self.counters
                .mapped
                .expect("mapped")
                .add(counter_offset as usize)
                .cast::<u32>()
                .write_unaligned(0);
        }
        self.next_offset += size;
        self.next_counter += 1;
        self.pending.push(capture);
        self.captured += 1;
        Some(CaptureOp {
            buffer: self.positions.buffer,
            offset: capture.offset,
            size,
            counters: self.counters.buffer,
            counter_offset,
        })
    }

    /// `EVENT_WRITE_EXT` at `address`: the draws captured since the last event are its own
    pub(crate) fn event(&mut self, address: u32) {
        let draws = std::mem::take(&mut self.pending);
        if !draws.is_empty() {
            self.events.push((address, draws));
        }
    }

    pub(crate) fn has_events(&self) -> bool {
        !self.events.is_empty()
    }

    /// Whether any transform feedback captures were recorded since the last reset.
    pub(crate) fn has_captures(&self) -> bool {
        self.next_counter > 0
    }

    /// Destroys the transform feedback buffers; the GPU must be idle.
    pub(crate) fn destroy(&self, context: &crate::context::Context) {
        context.destroy_buffer(&self.positions);
        context.destroy_buffer(&self.counters);
    }

    /// After the captured draws finished on the GPU: every event's extents written to guest
    /// memory where it named (the words as the command processor writes them: two 16-bit
    /// values a word, the first in the high half), then the room is free again
    pub(crate) fn write(&mut self, bus: &mut dyn frey_gpu::bus::GpuBus, dump: Option<u64>) {
        let (positions, counters) = (
            self.positions.mapped.expect("mapped"),
            self.counters.mapped.expect("mapped"),
        );
        for (address, draws) in std::mem::take(&mut self.events) {
            let mut extents: Option<[u16; 6]> = None;
            for capture in draws {
                let draw = if capture.offset == u64::MAX {
                    WHOLE_SURFACE
                } else {
                    // SAFETY: the counter and the positions inside their mapped buffers, written
                    // by the finished submission (made visible to the host by its barrier)
                    let bytes = unsafe {
                        counters
                            .add((u64::from(capture.counter) * COUNTER_BYTES) as usize)
                            .cast::<u32>()
                            .read_unaligned()
                    };
                    let bytes_u64 = u64::from(bytes);
                    let count = (bytes_u64 / VERTEX_BYTES) as usize;
                    if count == 0 {
                        // Transform feedback writes every primitive the draw assembled, before
                        // clipping and culling: none means nothing was captured (a pipeline
                        // without the capture), not an empty draw
                        self.uncaptured += 1;
                        WHOLE_SURFACE
                    } else if bytes_u64 > capture.size {
                        // Guard against reading past the reserved slice if the counter overflows
                        self.overflows += 1;
                        WHOLE_SURFACE
                    } else {
                        let vertices = unsafe {
                            std::slice::from_raw_parts(
                                positions.add(capture.offset as usize).cast::<[f32; 4]>(),
                                count,
                            )
                        };
                        let draw = screen_extents(
                            vertices,
                            &capture.viewport,
                            capture.window,
                            capture.scale,
                        );
                        if let Some(frame) = dump {
                            let v = |i: usize| vertices.get(i).copied().unwrap_or_default();
                            eprintln!(
                                "extents dump {frame} event {address:08X} vertices {count} viewport ({:.1},{:.1} {:.1}x{:.1}) window {:?} scale {} first {:?} {:?} {:?} -> {:?}",
                                capture.viewport.x, capture.viewport.y, capture.viewport.width, capture.viewport.height,
                                capture.window, capture.scale, v(0), v(1), v(2), draw
                            );
                        }
                        draw
                    }
                };
                extents = Some(match extents {
                    Some(sum) => union(sum, draw),
                    None => draw,
                });
            }
            // Debugging (FREY_EXTENTS_WHOLE=1): captured and waited for as usual, but the title
            // is told the whole surface, to tell the capture's cost from what the title does
            // with real extents
            static WHOLE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
                std::env::var("FREY_EXTENTS_WHOLE").is_ok_and(|v| v == "1")
            });
            let extents = if *WHOLE {
                WHOLE_SURFACE
            } else {
                extents.unwrap_or(WHOLE_SURFACE)
            };
            if let Some(frame) = dump {
                eprintln!("extents dump {frame} written {address:08X} {extents:?}");
            }
            if extents == WHOLE_SURFACE {
                self.whole += 1;
            }
            for (index, pair) in extents.chunks(2).enumerate() {
                let word = (pair[0] as u32) << 16 | pair[1] as u32;
                bus.write_physical(address + 4 * index as u32, word);
            }
            self.written += 1;
        }
        self.reset();
    }

    /// Captures and events dropped (a frame ended without the interrupt that reads them)
    pub(crate) fn reset(&mut self) {
        self.pending.clear();
        self.events.clear();
        self.next_offset = 0;
        self.next_counter = 0;
        self.armed = false;
    }
}

/// The union of two extents
fn union(a: [u16; 6], b: [u16; 6]) -> [u16; 6] {
    [
        a[0].min(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].max(b[3]),
        a[4].min(b[4]),
        a[5].max(b[5]),
    ]
}

/// The window rectangle and depth range of clip-space `vertices` drawn with `viewport` into a
/// target at resolution `scale` with the window offset `window` (EDRAM = screen + offset):
/// their bounding box, clamped to what the extents hold. A vertex at or behind the eye
/// (w <= 0) gives the whole surface: its projection is not where it is drawn
pub(crate) fn screen_extents(
    vertices: &[[f32; 4]],
    viewport: &vk::Viewport,
    window: (i32, i32),
    scale: u32,
) -> [u16; 6] {
    if vertices.is_empty() {
        // Nothing drawn: an empty rectangle no band contains
        return [MAX_COORDINATE, 0, MAX_COORDINATE, 0, MAX_DEPTH, 0];
    }
    let scale = scale.max(1) as f32;
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    let (mut min_z, mut max_z) = (f32::MAX, f32::MIN);
    for &[x, y, z, w] in vertices {
        if !(w > 0.0) || !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return WHOLE_SURFACE;
        }
        let (nx, ny, nz) = (x / w, y / w, z / w);
        // Vulkan's viewport transform, then the target's pixels back to the window's
        let fx = (viewport.x + (nx + 1.0) * 0.5 * viewport.width) / scale - window.0 as f32;
        let fy = (viewport.y + (ny + 1.0) * 0.5 * viewport.height) / scale - window.1 as f32;
        let fz = viewport.min_depth + nz * (viewport.max_depth - viewport.min_depth);
        min_x = min_x.min(fx);
        max_x = max_x.max(fx);
        min_y = min_y.min(fy);
        max_y = max_y.max(fy);
        min_z = min_z.min(fz);
        max_z = max_z.max(fz);
    }
    let coordinate = |v: f32, up: bool| -> u16 {
        let v = if up { v.ceil() } else { v.floor() };
        v.clamp(0.0, f32::from(MAX_COORDINATE)) as u16
    };
    let depth = |v: f32| -> u16 { (v.clamp(0.0, 1.0) * f32::from(MAX_DEPTH)).round() as u16 };
    [
        coordinate(min_x, false),
        coordinate(max_x, true),
        coordinate(min_y, false),
        coordinate(max_y, true),
        depth(min_z),
        depth(max_z),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn viewport(width: f32, height: f32) -> vk::Viewport {
        vk::Viewport {
            x: 0.0,
            y: 0.0,
            width,
            height,
            min_depth: 0.0,
            max_depth: 1.0,
        }
    }

    /// A triangle in the lower right quarter of a 1120x720 window: its pixel rectangle
    #[test]
    fn a_triangle_gives_its_window_rectangle() {
        let vertices = [
            [0.0, 0.0, 0.5, 1.0],
            [1.0, 0.0, 0.5, 1.0],
            [1.0, 1.0, 0.25, 1.0],
        ];
        assert_eq!(
            screen_extents(&vertices, &viewport(1120.0, 720.0), (0, 0), 1),
            [560, 1120, 360, 720, 16384, 32768]
        );
    }

    /// The w divide, the resolution scale and a band's window offset (-576: EDRAM rows 0-144
    /// show screen rows 576-720) give window coordinates
    #[test]
    fn scale_and_window_offset_give_window_coordinates() {
        let vertices = [[-2.0, -2.0, 0.0, 2.0], [2.0, 2.0, 0.0, 2.0]];
        // Target pixels 0..2240 x 0..288 at scale 2: EDRAM 0..1120 x 0..144, screen rows 576..720
        assert_eq!(
            screen_extents(&vertices, &viewport(2240.0, 288.0), (0, -576), 2)[..4],
            [0, 1120, 576, 720]
        );
    }

    /// A vertex behind the eye: its projection lies, the whole surface is reported
    #[test]
    fn a_vertex_behind_the_eye_gives_the_whole_surface() {
        let vertices = [[0.0, 0.0, 0.5, 1.0], [0.0, 0.0, 0.5, -1.0]];
        assert_eq!(
            screen_extents(&vertices, &viewport(1120.0, 720.0), (0, 0), 1),
            WHOLE_SURFACE
        );
    }

    /// Off screen to the right: clamped to the largest coordinate, no band contains it
    #[test]
    fn off_screen_draws_clamp_outside_every_band() {
        let vertices = [[20000.0, 0.0, 0.5, 1.0], [30000.0, 0.0, 0.5, 1.0]];
        let extents = screen_extents(&vertices, &viewport(1120.0, 720.0), (0, 0), 1);
        assert_eq!(extents[0], MAX_COORDINATE);
        assert_eq!(extents[1], MAX_COORDINATE);
    }

    /// Two draws of one event: the union of their rectangles
    #[test]
    fn an_events_draws_unite() {
        assert_eq!(
            union([10, 20, 30, 40, 5, 6], [0, 15, 35, 50, 4, 9]),
            [0, 20, 30, 50, 4, 9]
        );
    }

    /// Negative-height Vulkan viewport (Y-flip): min_y/max_y still bracket the flipped vertices
    #[test]
    fn negative_height_viewport_maps_y_correctly() {
        let flipped = vk::Viewport {
            x: 0.0,
            y: 720.0,
            width: 1280.0,
            height: -720.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let vertices = [[-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.5, 1.0]];
        assert_eq!(
            screen_extents(&vertices, &flipped, (0, 0), 1)[..4],
            [0, 640, 0, 360]
        );
    }
}
