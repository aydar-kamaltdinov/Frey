// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Conservative screen bounds for indexed triangles with a proven vertex position transform.

use ash::vk;

mod cache;
mod program;
#[cfg(test)]
mod tests;

pub(crate) use cache::Cache;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ObjectBounds {
    min: [f32; 4],
    max: [f32; 4],
}

impl ObjectBounds {
    pub(crate) fn from_vertex(vertex: [f32; 4]) -> Self {
        let mut bounds = Self {
            min: vertex,
            max: vertex,
        };
        bounds.include(vertex);
        bounds
    }

    pub(crate) fn include(&mut self, vertex: [f32; 4]) {
        for (i, value) in vertex.into_iter().enumerate() {
            self.min[i] = self.min[i].min(value);
            self.max[i] = self.max[i].max(value);
            // A half-float format may flush a source subnormal during unpacking.
            // Include zero for single-float values in the same range as well.
            if value.abs() < (1.0 / 16384.0) {
                self.min[i] = self.min[i].min(0.0);
                self.max[i] = self.max[i].max(0.0);
            }
        }
    }

    /// Clip x/y must be the native viewport projection of the exported position (sign-flipped
    /// x for a negative guest x-scale). The renderer supplies that viewport and its optional
    /// subpixel snap parameters. Only filled triangles are eligible for raster rejection.
    pub(crate) fn project(
        self,
        matrix: [[f32; 4]; 4],
        viewport: vk::Viewport,
        snap: [f32; 8],
        x_sign: f32,
    ) -> Option<ScreenBounds> {
        let window = [viewport.x, viewport.y, viewport.width, viewport.height];
        if !window
            .iter()
            .chain(snap.iter())
            .all(|x| x.is_finite() && x.abs() <= 8192.0)
            || !matches!(x_sign, -1.0 | 1.0)
        {
            return None;
        }
        let ndc = self.projected_xy(matrix)?;
        let mut bounds = ScreenBounds {
            axes: [Interval::EMPTY; 2],
        };
        for (axis, mut values) in ndc.into_iter().enumerate() {
            if values.magnitude() > 256.0 {
                return None;
            }
            if axis == 0 {
                values = values.mul(x_sign.into());
            }
            if snap[0] != 0.0 {
                let original = ndc[axis].round_shader(4.0);
                let offset = snap[2 * axis + 1] as f64;
                let window_coordinate = original
                    .mul(snap[2 * axis] as f64)
                    .round_shader(1.0)
                    .add(offset)
                    .round_shader(1.0);
                let snapped = window_coordinate
                    .mul(snap[4] as f64)
                    .round_shader(1.0)
                    // All four fixed-point modes lie within one step. The round-nearest paths
                    // may additionally round the operation adding or subtracting half a step.
                    .round_shader(2.0)
                    .pad(1.0)
                    .mul(snap[5] as f64)
                    .round_shader(1.0)
                    .add(-offset)
                    .round_shader(1.0)
                    .mul(snap[6 + axis] as f64)
                    .round_shader(2.0);
                // Guard-band fallback uses the unsnapped shader position.
                values = values.union(snapped);
            }
            // Fixed-function math has a weaker spec bound (~1e-5). Pad its intermediate
            // magnitudes before potential cancellation and leave a pixel for raster precision.
            let scale = window[axis + 2] as f64 * 0.5;
            let origin = window[axis] as f64;
            let raster_error = (values.magnitude().mul_add(1.0, 1.0) * scale.abs() + origin.abs())
                * (1.0 / 16384.0);
            bounds.axes[axis] = values
                .add(1.0)
                .mul(scale)
                .add(origin)
                .pad(1.0 + raster_error);
        }
        Some(bounds)
    }

    fn projected_xy(self, matrix: [[f32; 4]; 4]) -> Option<[Interval; 2]> {
        if !matrix
            .iter()
            .flatten()
            .chain(self.min.iter())
            .chain(self.max.iter())
            .all(|x| x.is_finite() && x.abs() <= (1 << 24) as f32)
        {
            return None;
        }
        let magnitude: [f64; 4] =
            std::array::from_fn(|i| self.min[i].abs().max(self.max[i].abs()).into());
        let error = matrix.map(|row| {
            let abs_products: f64 = row
                .into_iter()
                .zip(magnitude)
                .map(|(c, x)| (c as f64).abs() * x)
                .sum();
            // Room for the four products and the translated compensated DOT4, including
            // subnormal constants and products optionally flushed to zero.
            abs_products * (1.0 / 65536.0)
                + f64::from(f32::MIN_POSITIVE) * (128.0 + magnitude.iter().sum::<f64>())
        });
        // A linear-fractional function with positive w has its extrema at box corners.
        // Its values along a segment are weighted averages of the endpoints with positive
        // homogeneous weights. This also holds after independently adding each error bound.
        let variable = (0..4)
            .filter(|&i| self.min[i] != self.max[i])
            .fold(0usize, |mask, i| mask | 1 << i);
        let mut corner = variable;
        let mut ranges = [Interval::EMPTY; 2];
        loop {
            let point = std::array::from_fn(|i| {
                (if corner & (1 << i) != 0 {
                    self.max[i]
                } else {
                    self.min[i]
                })
                .into()
            });
            let w = dot(matrix[3], point);
            let w_low = w - error[3];
            let w_high = w + error[3];
            if w_low < (1.0 / 65536.0) {
                return None;
            }
            for (axis, values) in ranges.iter_mut().enumerate() {
                let v = dot(matrix[axis], point);
                let low = v - error[axis];
                let high = v + error[axis];
                *values = values.union(Interval {
                    min: low / if low < 0.0 { w_low } else { w_high },
                    max: high / if high >= 0.0 { w_low } else { w_high },
                });
            }
            if corner == 0 {
                break;
            }
            corner = (corner - 1) & variable;
        }
        Some(ranges)
    }
}

fn dot(row: [f32; 4], position: [f64; 4]) -> f64 {
    row.into_iter()
        .zip(position)
        .map(|(c, v)| c as f64 * v)
        .sum()
}

#[derive(Clone, Copy, Debug)]
struct Interval {
    min: f64,
    max: f64,
}

impl Interval {
    const EMPTY: Self = Self {
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
    };

    fn magnitude(self) -> f64 {
        self.min.abs().max(self.max.abs())
    }

    fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    fn pad(self, width: f64) -> Self {
        Self {
            min: self.min - width,
            max: self.max + width,
        }
    }

    fn add(self, value: f64) -> Self {
        Self {
            min: self.min + value,
            max: self.max + value,
        }
    }

    fn mul(self, value: f64) -> Self {
        let a = self.min * value;
        let b = self.max * value;
        Self {
            min: a.min(b),
            max: a.max(b),
        }
    }

    fn round_shader(self, ulps: f64) -> Self {
        self.pad(ulps * (self.magnitude() * f64::from(f32::EPSILON) + f64::from(f32::MIN_POSITIVE)))
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ScreenBounds {
    axes: [Interval; 2],
}

impl ScreenBounds {
    /// Strictly outside the scissor even after outward rounding. Equality retains the draw.
    pub(crate) fn misses(self, scissor: vk::Rect2D) -> bool {
        let min = [scissor.offset.x, scissor.offset.y];
        let ext = [scissor.extent.width, scissor.extent.height];
        self.axes.into_iter().enumerate().any(|(i, axis)| {
            let low = min[i] as f64;
            axis.max < low || axis.min > low + ext[i] as f64
        })
    }
}
