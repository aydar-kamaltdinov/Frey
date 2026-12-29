// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Finalize guest exports. Pixel alpha testing precedes color conversion.
//! Vertex clipping uses the original depth even when the stored depth is biased.

use super::*;

impl Builder {
    pub(super) fn epilogue(&mut self, zero: Id) {
        match self.stage {
            Stage::Pixel => self.pixel_epilogue(),
            Stage::Vertex => self.vertex_epilogue(zero),
        }
    }

    fn pixel_epilogue(&mut self) {
        self.show_register();
        self.finish_colors();
        let mut z = if self.stage_interface.frag_depth.is_some() {
            let raw = self.compute(op::LOAD, self.vec4, &[self.raw_point_size]);
            // Debugging (env FREY_DEPTH_EXPORT_ONE): every exported depth 1.0
            if depth_export_one() {
                self.fconst(1.0)
            } else {
                self.component(raw, 0)
            }
        } else if self.depth_output != DepthOutput::Native {
            let coord = self.fragment_coordinates();
            let pixel = self.compute(op::LOAD, self.vec4, &[coord]);
            self.component(pixel, 2)
        } else {
            return;
        };
        if self.depth_output != DepthOutput::Native {
            z = self.float24_lower_bound(z);
        }
        let output = self.fragment_depth();
        self.code(op::STORE, &[output, z]);
    }

    /// Store the first FP32 value rounding to the same E4M20 code. Ordered
    /// comparisons (including equality) are unchanged. For interpolated depth
    /// this is <= z, allowing DepthLess even when rounding would increase z.
    /// See depth_color::attachment_depth for clears and EDRAM loads.
    fn float24_lower_bound(&mut self, z: Id) -> Id {
        let (f, u) = (self.float, self.uint);
        let zero = self.fconst(0.0);
        let one = self.fconst(1.0);
        let z = self.glsl(f, glsl::N_CLAMP, &[z, zero, one]);

        // Above 2^-14 a bin spans eight floats. Round to nearest even, then
        // back up four floats to the midpoint, even at a power of two.
        let [shift, mask, keep, half] = [3, 1, !7, 4].map(|v| self.m.uint_constant(v));
        let bits = self.compute(op::BITCAST, u, &[z]);
        let high = self.compute(op::SHIFT_RIGHT_LOGICAL, u, &[bits, shift]);
        let odd = self.compute(op::BITWISE_AND, u, &[high, mask]);
        let bias = self.compute(op::I_ADD, u, &[shift, odd]);
        let rounded = self.compute(op::I_ADD, u, &[bits, bias]);
        let normal = self.compute(op::BITWISE_AND, u, &[rounded, keep]);
        let midpoint = self.compute(op::I_SUB, u, &[normal, half]);
        let code = self.compute(op::SHIFT_RIGHT_LOGICAL, u, &[normal, shift]);

        // The smallest normal also has a subnormal predecessor. Its
        // lower midpoint is still half a fixed step (2^-35) below it.
        let threshold = self.fconst(2f32.powi(-14));
        // Compare as floats so that -0.0 also takes the zero path.
        let centre = self.compute(op::BITCAST, f, &[normal]);
        let tiny = self.compute(
            op::F_ORD_LESS_THAN_EQUAL,
            self.boolean,
            &[centre, threshold],
        );
        let limited = self.glsl(f, glsl::F_MIN, &[z, threshold]);
        let scale = self.fconst(2f32.powi(34));
        let scaled = self.compute(op::F_MUL, f, &[limited, scale]);
        let integer = self.glsl(f, glsl::ROUND_EVEN, &[scaled]);
        let small_code = self.compute(op::CONVERT_F_TO_U, u, &[integer]);
        let half_step = self.fconst(0.5);
        let edge = self.compute(op::F_SUB, f, &[integer, half_step]);
        let edge = self.glsl(f, glsl::F_MAX, &[edge, zero]);
        let step = self.fconst(2f32.powi(-34));
        let small = self.compute(op::F_MUL, f, &[edge, step]);
        let small = self.compute(op::BITCAST, u, &[small]);

        // Ties belong to the even bin. For odd bins take the next float.
        let midpoint = self.select(u, tiny, small, midpoint);
        let code = self.select(u, tiny, small_code, code);
        let odd = self.compute(op::BITWISE_AND, u, &[code, mask]);
        let lower = self.compute(op::I_ADD, u, &[midpoint, odd]);
        self.compute(op::BITCAST, f, &[lower])
    }

    /// The alpha test on color 0's alpha: the function's bits pass when alpha is less (1),
    /// equal (2) or greater (4) than the reference (adreno_compare_func: LEQUAL 3, NOTEQUAL
    /// 5, GEQUAL 6, ALWAYS 7, NEVER 0); a failing pixel is discarded.
    fn alpha_test(&mut self, color: Id, test: Id) {
        let (uint, boolean) = (self.uint, self.boolean);
        let alpha = self.component(color, 3);
        let function = self.component(test, 0);
        let function = self.compute(op::CONVERT_F_TO_U, uint, &[function]);
        let reference = self.component(test, 1);
        let less = self.compute(op::F_ORD_GREATER_THAN, boolean, &[reference, alpha]);
        let equal = self.compute(op::F_ORD_EQUAL, boolean, &[alpha, reference]);
        let greater = self.compute(op::F_ORD_GREATER_THAN, boolean, &[alpha, reference]);
        // Ordered comparisons are mutually exclusive. With a NaN all three
        // are false, but a draw with alpha testing disabled must still pass.
        let [zero, lt, eq, gt, always] =
            [0, 1, 2, 4, ALPHA_FUNCTION_ALWAYS].map(|n| self.m.uint_constant(n));
        let bit = self.select(uint, greater, gt, zero);
        let bit = self.select(uint, equal, eq, bit);
        let bit = self.select(uint, less, lt, bit);
        let matched = self.compute(op::BITWISE_AND, uint, &[function, bit]);
        let missed = self.compute(op::I_EQUAL, boolean, &[matched, zero]);
        let enabled = self.compute(op::I_NOT_EQUAL, boolean, &[function, always]);
        let fail = self.compute(op::LOGICAL_AND, boolean, &[enabled, missed]);
        self.kill_if(fail);
    }

    /// Clamps colour outputs dynamically based on `PIXEL_ALPHA_TEST_VECTOR.zw`
    /// (`z` = 2:10:10:10 float target bitmask, `w` = 2:10:10:10 unorm target bitmask), so
    /// pixel shaders never need to recompile when bound to different render-target formats.
    fn finish_colors(&mut self) {
        const FLOAT10_MAX: f32 = 31.875;
        if self.usage.colors == 0 {
            return;
        }
        let (vec4, uint, boolean) = (self.vec4, self.uint, self.boolean);
        let test = self.load_uniform(PIXEL_ALPHA_TEST_VECTOR);
        let biases = self.load_uniform(PIXEL_COLOR_BIAS_VECTOR);
        let float10_f = self.component(test, 2);
        let unorm_f = self.component(test, 3);
        let float10_mask = self.compute(op::CONVERT_F_TO_U, uint, &[float10_f]);
        let unorm_mask = self.compute(op::CONVERT_F_TO_U, uint, &[unorm_f]);
        let uint_zero = self.m.uint_constant(0);
        let low = self.vconst([0.0; 4]);
        let high_float10 = self.vconst([FLOAT10_MAX, FLOAT10_MAX, FLOAT10_MAX, 1.0]);
        let high_unorm = self.vconst([1.0; 4]);
        for target in 0..COLOR_TARGETS {
            let Some(output) = self.stage_interface.outputs[target as usize] else {
                continue;
            };
            let raw = self.compute(op::LOAD, vec4, &[output]);
            // Alpha testing uses the unscaled color. A redundant discard can prevent early Z.
            if target == 0 && !self.skip_fixed_alpha_test {
                self.alpha_test(raw, test);
            }
            // RB_COLOR_INFO.COLOR_EXP_BIAS scales the colour before blending, alpha too: Red Dead
            // Redemption draws its menu over the HDR scene with bias 4 and alpha 1/16 for opaque
            let bias = self.component(biases, target);
            let scale_vec = self.splat(bias);
            let color = self.compute(op::F_MUL, vec4, &[raw, scale_vec]);
            let bit = self.m.uint_constant(1u32 << target);
            let f10_bits = self.compute(op::BITWISE_AND, uint, &[float10_mask, bit]);
            let is_float10 = self.compute(op::I_NOT_EQUAL, boolean, &[f10_bits, uint_zero]);
            let unorm_bits = self.compute(op::BITWISE_AND, uint, &[unorm_mask, bit]);
            let is_unorm = self.compute(op::I_NOT_EQUAL, boolean, &[unorm_bits, uint_zero]);
            let needs_clamp = self.compute(op::LOGICAL_OR, boolean, &[is_float10, is_unorm]);
            let high = self.select(vec4, is_float10, high_float10, high_unorm);
            let clamped = self.glsl(vec4, glsl::N_CLAMP, &[color, low, high]);
            let final_color = self.select(vec4, needs_clamp, clamped, color);
            self.store(output, vec4, final_color);
        }
    }

    fn vertex_epilogue(&mut self, zero: Id) {
        let raw = self.compute(op::LOAD, self.vec4, &[self.raw_position]);
        let mut clip = self.project_position(raw, zero);
        self.snap_to_subpixels(raw, &mut clip, zero);
        let [x, y, z, w] = clip;
        // Member 3 holds the point size, polygon offset and sprite size bounds.
        let point = self.push_vector(3, self.vec4);
        let offset = self.component(point, 1);
        let depth = self.offset_depth(z, w, offset);
        let position = self.compute(op::COMPOSITE_CONSTRUCT, self.vec4, &[x, y, depth, w]);
        self.code(op::STORE, &[self.stage_interface.position, position]);
        if CAPTURE_THIS.get() {
            self.capture_position(raw, position);
        }
        self.export_point_size(point, zero);
    }

    fn project_position(&mut self, raw: Id, zero: Id) -> [Id; 4] {
        let vec3 = self.m.vector(self.float, 3);
        let bvec3 = self.m.vector(self.boolean, 3);
        let xy = self.push_vector(0, self.vec4);
        let zt = self.push_vector(1, self.vec4);
        // The two push vectors hold three scale/offset pairs, then the XY and Z flags.
        let scale = self.compute(op::VECTOR_SHUFFLE, vec3, &[xy, zt, 0, 2, 4]);
        let offset = self.compute(op::VECTOR_SHUFFLE, vec3, &[xy, zt, 1, 3, 5]);
        let flags = self.compute(op::VECTOR_SHUFFLE, vec3, &[xy, zt, 6, 6, 7]);
        let xyz = self.compute(op::VECTOR_SHUFFLE, vec3, &[raw, raw, 0, 1, 2]);
        let w = self.component(raw, 3);

        // Project directly in clip space. Dividing and multiplying by W would lose
        // depth precision in GEQUAL passes and produce NaNs for vertices at W = 0.
        let scaled = self.compute(op::F_MUL, vec3, &[xyz, scale]);
        let offset_w = self.compute(op::VECTOR_TIMES_SCALAR, vec3, &[offset, w]);
        let projected = self.compute(op::F_ADD, vec3, &[scaled, offset_w]);
        let ndc = self.compute(op::F_ADD, vec3, &[scaled, offset]);
        let window = self.compute(op::VECTOR_TIMES_SCALAR, vec3, &[ndc, w]);
        let zeros = self.m.constant_composite(vec3, &[zero; 3]);
        let is_window = self.compute(op::F_ORD_NOT_EQUAL, bvec3, &[flags, zeros]);
        let clip = self.compute(op::SELECT, vec3, &[is_window, window, projected]);
        let [x, y, z] = [0, 1, 2].map(|i| self.component(clip, i));
        [x, y, z, w]
    }

    fn snap_to_subpixels(&mut self, raw: Id, clip: &mut [Id; 4], zero: Id) {
        let (float, boolean, vec4) = (self.float, self.boolean, self.vec4);
        let w = clip[3];
        // Xenos PA_SU_VTX_CNTL converts projected screen X/Y from IEEE float to fixed-point
        // subpixels BEFORE adding PA_SC_WINDOW_OFFSET (AMD Radeon R6xx 3D Register Reference
        // Guide, pp. 47 & 51). Without snapping in unshifted window space first, tiled EDRAM
        // passes with different PA_SC_WINDOW_OFFSET (e.g. wy = 0 vs -256 / -512) land at
        // different float32 exponents in vk::Viewport and round 1/256 px apart, shifting
        // interpolated triangle depth past tight GEQUAL multipass biases (Gears of War armor).
        let vport = self.push_vector(5, vec4);
        let su_vtx = self.push_vector(6, vec4);
        let vec2 = self.m.vector(float, 2);
        let bvec2 = self.m.vector(boolean, 2);
        let xy = self.compute(op::VECTOR_SHUFFLE, vec2, &[raw, raw, 0, 1]);
        let scale = self.compute(op::VECTOR_SHUFFLE, vec2, &[vport, vport, 0, 2]);
        let offset = self.compute(op::VECTOR_SHUFFLE, vec2, &[vport, vport, 1, 3]);
        let inv_scale = self.compute(op::VECTOR_SHUFFLE, vec2, &[su_vtx, su_vtx, 2, 3]);
        let quant = self.component(su_vtx, 0);
        let inv_quant = self.component(su_vtx, 1);

        let sx = self.component(vport, 0);
        let enabled = self.compute(op::F_ORD_NOT_EQUAL, boolean, &[sx, zero]);
        let w_pos = self.compute(op::F_ORD_GREATER_THAN, boolean, &[w, zero]);
        let one = self.fconst(1.0);
        let safe_w = self.compute(op::SELECT, float, &[w_pos, w, one]);
        let divisor = self.compute(op::COMPOSITE_CONSTRUCT, vec2, &[safe_w; 2]);
        let ndc = self.compute(op::F_DIV, vec2, &[xy, divisor]);
        let scaled = self.compute(op::F_MUL, vec2, &[ndc, scale]);
        let window = self.compute(op::F_ADD, vec2, &[scaled, offset]);

        // Both coordinates must be in range, or the vertex keeps its original position.
        let limit = self.fconst(GUARD_BAND_LIMIT);
        let limits = self.m.constant_composite(vec2, &[limit; 2]);
        let abs = self.glsl(vec2, glsl::F_ABS, &[window]);
        let inside = self.compute(op::F_ORD_LESS_THAN_EQUAL, bvec2, &[abs, limits]);
        let both = self.compute(op::ALL, boolean, &[inside]);
        let projected = self.compute(op::LOGICAL_AND, boolean, &[enabled, w_pos]);
        let snap = self.compute(op::LOGICAL_AND, boolean, &[projected, both]);

        let sub = self.compute(op::VECTOR_TIMES_SCALAR, vec2, &[window, quant]);
        let q = self.round_subpixels(sub, self.stage_interface.round_mode);
        let aligned = self.compute(op::VECTOR_TIMES_SCALAR, vec2, &[q, inv_quant]);
        let centered = self.compute(op::F_SUB, vec2, &[aligned, offset]);
        let normalized = self.compute(op::F_MUL, vec2, &[centered, inv_scale]);
        let snapped = self.compute(op::VECTOR_TIMES_SCALAR, vec2, &[normalized, w]);
        for (axis, original) in clip[..2].iter_mut().enumerate() {
            let value = self.component(snapped, axis as u32);
            *original = self.compute(op::SELECT, float, &[snap, value, *original]);
        }
    }

    fn round_subpixels(&mut self, sub: Id, round_mode: Id) -> Id {
        let vec2 = self.m.vector(self.float, 2);
        let bvec2 = self.m.vector(self.boolean, 2);
        let modes = [0, 1, 2].map(|mode| {
            let mode = self.m.uint_constant(mode);
            let active = self.compute(op::I_EQUAL, self.boolean, &[round_mode, mode]);
            self.compute(op::COMPOSITE_CONSTRUCT, bvec2, &[active; 2])
        });
        let [is_trunc, is_round, is_even] = modes;
        let half = self.fconst(0.5);
        let half = self.m.constant_composite(vec2, &[half; 2]);
        let q_trunc = self.glsl(vec2, glsl::FLOOR, &[sub]);
        let sub_half = self.compute(op::F_ADD, vec2, &[sub, half]);
        let q_round = self.glsl(vec2, glsl::FLOOR, &[sub_half]);
        let q_even = self.glsl(vec2, glsl::ROUND_EVEN, &[sub]);
        let diff = self.compute(op::F_SUB, vec2, &[sub, q_even]);
        let abs_diff = self.glsl(vec2, glsl::F_ABS, &[diff]);
        let is_tie = self.compute(op::F_ORD_EQUAL, bvec2, &[abs_diff, half]);
        let odd_tie = self.compute(op::F_ADD, vec2, &[sub, diff]);
        let q_odd = self.compute(op::SELECT, vec2, &[is_tie, odd_tie, q_even]);
        let q = self.compute(op::SELECT, vec2, &[is_even, q_even, q_odd]);
        let q = self.compute(op::SELECT, vec2, &[is_round, q_round, q]);
        self.compute(op::SELECT, vec2, &[is_trunc, q_trunc, q])
    }

    fn offset_depth(&mut self, unbiased_z: Id, w: Id, offset: Id) -> Id {
        let float = self.float;
        let moved = self.compute(op::F_MUL, float, &[offset, w]);
        let depth = self.compute(op::F_ADD, float, &[unbiased_z, moved]);
        // The guest clips against 0 <= Z <= W before applying polygon offset.
        if let Some(distances) = self.stage_interface.clip_distance {
            let far = self.compute(op::F_SUB, float, &[w, unbiased_z]);
            let float_output = self.m.pointer(value::STORAGE_OUTPUT, float);
            for (index, distance) in [unbiased_z, far].into_iter().enumerate() {
                let index = self.m.int_constant(index as i32);
                let element = self.compute(op::ACCESS_CHAIN, float_output, &[distances, index]);
                self.code(op::STORE, &[element, distance]);
            }
        }
        depth
    }

    fn export_point_size(&mut self, point: Id, zero: Id) {
        let (float, boolean, vec4) = (self.float, self.boolean, self.vec4);
        // Sprite mode clamps the exported diameter to PA_SU_POINT_MINMAX.
        // Without an export, clamp zero to the minimum (Fable II occlusion points).
        // Other modes use PA_SU_POINT_SIZE directly.
        let register_size = self.component(point, 0);
        let (min, max) = (self.component(point, 2), self.component(point, 3));
        let exported = if self.writes_point_size {
            let raw = self.compute(op::LOAD, vec4, &[self.raw_point_size]);
            self.component(raw, 0)
        } else {
            zero
        };
        let clamped = self.glsl(float, glsl::N_CLAMP, &[exported, min, max]);
        let sprite = self.compute(op::F_ORD_GREATER_THAN, boolean, &[max, zero]);
        let size = self.compute(op::SELECT, float, &[sprite, clamped, register_size]);
        self.code(op::STORE, &[self.stage_interface.point_size, size]);
    }
}

#[test]
#[ignore = "requires a headless Vulkan device with vertex stores"]
fn subpixel_ties_round_independently_on_both_axes() {
    fn program(modes: [u32; 2]) -> Translated {
        let mut b = Builder::new(Stage::Vertex, 0, &ControlConstants::default());
        let raw = b.load_constant(0);
        let vec2 = b.m.vector(b.float, 2);
        let xy = b.compute(op::VECTOR_SHUFFLE, vec2, &[raw, raw, 0, 1]);
        let [a, c] = modes.map(|mode| {
            let mode = b.m.uint_constant(mode);
            b.round_subpixels(xy, mode)
        });
        let result = b.compute(op::VECTOR_SHUFFLE, b.vec4, &[a, c, 0, 1, 2, 3]);
        let address = b.vconst([0.0; 4]);
        b.memory_export(EXPORT_ADDRESS, 0xf, address).unwrap();
        b.memory_export(EXPORT_DATA_FIRST, 0xf, result).unwrap();
        b.finish()
    }

    let inputs =
        [[2.5_f32, -3.5, 0.0, 0.0], [-2.5, 3.5, 0.0, 0.0]].map(|pair| pair.map(f32::to_bits));
    let programs = [program([0, 1]), program([2, 3])];
    let Some(rows) = vertex_test::exports(programs, inputs.iter().map(|row| row.as_slice())) else {
        return;
    };
    // Each pair contains XY for floor, half-up, ties-to-even and ties-to-odd.
    assert_eq!(rows[0][0].map(f32::from_bits), [2.0, -4.0, 3.0, -3.0]);
    assert_eq!(rows[0][1].map(f32::from_bits), [2.0, -4.0, 3.0, -3.0]);
    assert_eq!(rows[1][0].map(f32::from_bits), [-3.0, 3.0, -2.0, 4.0]);
    assert_eq!(rows[1][1].map(f32::from_bits), [-2.0, 4.0, -3.0, 3.0]);
}
