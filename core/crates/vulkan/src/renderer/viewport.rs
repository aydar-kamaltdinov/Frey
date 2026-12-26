// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Xenos viewport shared by CPU culling and the vertex shader.

use super::*;
use frey_gpu::registers::Registers;

impl DrawViewport {
    pub(super) fn from_registers(r: &Registers, control: &DrawControl) -> Self {
        let vte = r.get(reg::PA_CL_VTE_CNTL);
        let vertex = r.get(reg::PA_SU_VTX_CNTL);
        let value = |index, default| {
            if vte & (1u32 << index) != 0 {
                f32::from_bits(r.get(reg::PA_CL_VPORT_XSCALE + index))
            } else {
                default
            }
        };
        let (sx, sy, sz) = (value(0, 1.0), value(2, 1.0), value(4, 1.0));
        let (ox, oy, oz) = (value(1, 0.0), value(3, 0.0), value(5, 0.0));
        let xy_as_is = (vte >> 8) & 1;
        let z_as_is = (vte >> 9) & 1;
        let scale = control.scale as f32;
        let target = control.target_key;
        let round_mode = vertex_round_mode(vertex);
        let msaa = (r.get(reg::RB_SURFACE_INFO) >> 16) & 3;
        let (cx, cy) = pixel_center(vertex, msaa, target.samples, ox, oy);

        // Snap before moving the window. EDRAM bands must agree on subpixel positions.
        let (wx, wy) = if r.get(reg::PA_SU_SC_MODE_CNTL) & VTX_WINDOW_OFFSET_ENABLE != 0 {
            window_offset(r.get(reg::PA_SC_WINDOW_OFFSET))
        } else {
            (0, 0)
        };
        let (x, y) = (cx + wx as f32, cy + wy as f32);

        if let Some(viewport) = projected_viewport(vte, control.clip_cntl, sx, sy, x, y, scale) {
            let quant = su_vtx_quant_steps(vertex) / scale;
            let (dx, dy) = (sx * scale, sy * scale);
            return Self {
                // Vulkan supports negative height. Mirror X in the shader instead.
                transform: [sx.signum(), 0.0, 1.0, 0.0, sz, oz, 0.0, z_as_is as f32],
                viewport,
                vport_snap: [
                    dx,
                    cx * scale,
                    dy,
                    cy * scale,
                    quant,
                    1.0 / quant,
                    1.0 / dx.abs(),
                    1.0 / dy,
                ],
                round_mode,
            };
        }

        // Fold the complete X/Y mapping into the shader only for a whole-target viewport.
        let (width, height) = (target.pitch as f32, TARGET_HEIGHT as f32);
        let (w, h) = (width / scale, height / scale);
        Self {
            transform: [
                2.0 * sx / w,
                2.0 * x / w - 1.0,
                2.0 * sy / h,
                2.0 * y / h - 1.0,
                sz,
                oz,
                xy_as_is as f32,
                z_as_is as f32,
            ],
            viewport: vk::Viewport::default()
                .width(width)
                .height(height)
                .max_depth(1.0),
            vport_snap: [0.0; 8],
            round_mode,
        }
    }

    /// The pixels [left, top, right, bottom) of the image a rectangle with these corners is
    /// certain to cover, none of it clipped away. An edge on a step of the subpixel grid stays
    /// there; one through pixels' centres takes them in at the left and the top, as for every
    /// draw. Any other edge may move by a step. None for a rectangle askew or in perspective
    pub(super) fn covered_pixels(
        &self,
        corners: &[[f32; 4]; 3],
        clip_disabled: bool,
    ) -> Option<[u32; 4]> {
        let [sx, ox, sy, oy, sz, oz, ..] = self.transform;
        let within = |z: f32| clip_disabled || (0.0..=1.0).contains(&z);
        if corners
            .iter()
            .any(|&[_, _, z, w]| w != 1.0 || !within(z) || !within(z * sz + oz))
        {
            return None;
        }
        // Three different corners of an upright rectangle: one shares its x with the second
        // and its y with the third
        let upright = (0..3).any(|at| {
            let [here, a, b] = [0, 1, 2].map(|step| corners[(at + step) % 3]);
            (here[0] == a[0] && here[1] == b[1]) || (here[1] == a[1] && here[0] == b[0])
        });
        if !upright {
            return None;
        }
        let step = self.vport_snap[5].max(HOST_SUBPIXEL);
        let settled = |edge: f32, inwards: f32| {
            let nearest = (edge / step).round() * step;
            if (edge - nearest).abs() <= POSITION_ERROR {
                nearest
            } else {
                edge + inwards * step
            }
        };
        let axis = |at: usize, scale: f32, offset: f32, origin: f32, extent: f32| {
            let edge = |value: f32| {
                let clip = (value * scale + offset).clamp(-1.0, 1.0);
                origin + (clip + 1.0) * 0.5 * extent
            };
            let edges = corners.map(|corner| edge(corner[at]));
            let low = edges.into_iter().fold(f32::INFINITY, f32::min);
            let high = edges.into_iter().fold(f32::NEG_INFINITY, f32::max);
            // Pixel n's centre is n + 0.5. A NaN comes out as an empty range
            let first = (settled(low, 1.0) - 0.5).ceil().max(0.0) as u32;
            let end = (settled(high, -1.0) - 0.5).ceil().max(0.0) as u32;
            (first < end).then_some((first, end))
        };
        let view = self.viewport;
        let (left, right) = axis(0, sx, ox, view.x, view.width)?;
        let (top, bottom) = axis(1, sy, oy, view.y, view.height)?;
        Some([left, top, right, bottom])
    }
}

/// How far off the rasterizer may place an edge: Vulkan promises 4 bits of subpixel precision
const HOST_SUBPIXEL: f32 = 1.0 / 16.0;
/// Pixels a position on the subpixel grid can be off by from f32 arithmetic (coordinates of
/// thousands of pixels keep 11 bits of fraction); the grid's rounding takes it back
const POSITION_ERROR: f32 = 1.0 / 1024.0;

/// Keep projected positions in the game's clip space within Vulkan's guaranteed limits.
fn projected_viewport(
    vte: u32,
    clip: u32,
    sx: f32,
    sy: f32,
    ox: f32,
    oy: f32,
    scale: f32,
) -> Option<vk::Viewport> {
    // Window-space draws and draws with clipping off can extend beyond the viewport.
    const XY_VIEWPORT: u32 = 0xF;
    const XY_AS_IS: u32 = 1 << 8;
    if vte & XY_VIEWPORT != XY_VIEWPORT || vte & XY_AS_IS != 0 || clip & CLIP_DISABLE != 0 {
        return None;
    }
    let (width, height) = (2.0 * sx.abs() * scale, 2.0 * sy * scale);
    let (x, y) = ((ox - sx.abs()) * scale, (oy - sy) * scale);
    let fits = (1.0..=4096.0).contains(&width)
        && (1.0..=4096.0).contains(&height.abs())
        && x >= -8192.0
        && x + width <= 8191.0
        && y.min(y + height) >= -8192.0
        && y.max(y + height) <= 8191.0;
    fits.then(|| {
        vk::Viewport::default()
            .x(x)
            .y(y)
            .width(width)
            .height(height)
            .max_depth(1.0)
    })
}

/// Direct3D's integer pixel centres need a half-pixel shift in Vulkan.
/// When 2x MSAA falls back to 1x, also account for the console's sample location.
fn pixel_center(vertex: u32, msaa: u32, samples: u32, ox: f32, oy: f32) -> (f32, f32) {
    let center = if vertex & PIX_CENTER_OPENGL == 0 {
        0.5
    } else {
        0.0
    };
    let (sample_x, sample_y) = match (msaa, samples) {
        (MSAA_2X_SAMPLES, 1) => MSAA_2X_SAMPLE,
        _ => (0.0, 0.0),
    };
    if msaa == MSAA_4X_SAMPLES && (ox.fract() != 0.0 || oy.fract() != 0.0) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            eprintln!("warning: 4x MSAA viewport offset ({ox}, {oy}) off whole pixels: its depth sample may not lie at the centre (MSAA_2X_SAMPLE)")
        });
    }
    (ox + center - sample_x, oy + center - sample_y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_x_scale_keeps_positive_width_and_inverted_y_keeps_negative_height() {
        let v = projected_viewport(0xf, 0, -320.0, -180.0, 320.0, 180.0, 2.0).unwrap();
        assert_eq!((v.x, v.y, v.width, v.height), (0.0, 720.0, 1280.0, -720.0));
    }

    /// A 640x360 target at (0, 0), its viewport the whole of it
    fn whole_view() -> DrawViewport {
        DrawViewport {
            transform: [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            viewport: projected_viewport(0xf, 0, 320.0, -180.0, 320.0, 180.0, 1.0).unwrap(),
            vport_snap: [0.0, 0.0, 0.0, 0.0, 16.0, 1.0 / 16.0, 0.0, 0.0],
            round_mode: 0,
        }
    }

    #[test]
    fn a_rectangle_covers_the_pixels_it_is_certain_to() {
        let view = whole_view();
        let corners = |l: f32, t: f32, r: f32, b: f32, z: f32| {
            [[l, t, z, 1.0], [r, t, z, 1.0], [r, b, z, 1.0]]
        };
        let whole = corners(-1.0, 1.0, 1.0, -1.0, 1.0);
        assert_eq!(view.covered_pixels(&whole, false), Some([0, 0, 640, 360]));
        // Larger than the view: no more than the view
        let larger = corners(-3.0, 3.0, 3.0, -3.0, 0.0);
        assert_eq!(view.covered_pixels(&larger, false), Some([0, 0, 640, 360]));
        // Direct3D 9's half a pixel: edges through centres, of which the left ones count
        let pixels = |x: f32| x / 320.0 - 1.0;
        let half = corners(pixels(0.5), 1.0, pixels(600.5), -1.0, 0.0);
        assert_eq!(view.covered_pixels(&half, false), Some([0, 0, 600, 360]));
        // An edge off the grid next to a centre: that pixel may be missed
        let off = corners(pixels(0.48), 1.0, pixels(600.52), -1.0, 0.0);
        assert_eq!(view.covered_pixels(&off, false), Some([1, 0, 600, 360]));
        // In front of the near plane: clipped, unless clipping is off
        let behind = corners(-1.0, 1.0, 1.0, -1.0, -0.5);
        assert_eq!(view.covered_pixels(&behind, false), None);
        assert_eq!(view.covered_pixels(&behind, true), Some([0, 0, 640, 360]));
    }

    #[test]
    fn a_rectangle_askew_or_in_perspective_covers_nothing_for_certain() {
        let view = whole_view();
        let askew = [
            [0.0, -1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
        ];
        assert_eq!(view.covered_pixels(&askew, false), None);
        let near = [
            [-1.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 2.0],
            [1.0, -1.0, 0.0, 1.0],
        ];
        assert_eq!(view.covered_pixels(&near, false), None);
        let nan = [
            [f32::NAN, 1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [1.0, -1.0, 0.0, 1.0],
        ];
        assert_eq!(view.covered_pixels(&nan, false), None);
    }

    #[test]
    fn whole_target_is_required_for_window_coordinates_or_unsupported_viewports() {
        let fits = |vte, clip, sx| projected_viewport(vte, clip, sx, 1.0, 0.0, 0.0, 1.0).is_some();
        assert!(fits(0xf, 0, 2048.0));
        assert!(!fits(0xf, 0, 2049.0));
        assert!(!fits(0xf, 0, f32::NAN));
        assert!(!fits(0xf, CLIP_DISABLE, 1.0));
        assert!(!fits(0x10f, 0, 1.0));
        assert!(!fits(0x7, 0, 1.0));
    }
}
