// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Rectangle lists whose vertex shader reads no vertex buffer: the corners come from the vertex
//! index alone (Halo: Reach's ambient occlusion pass), so there are no positions to complete
//! the fourth corner from before drawing (`geometry::expand_rectangles`).
//!
//! The guest shader becomes a function. The entry point calls it for the vertex's corner, or,
//! in the rectangle's second triangle, for all three corners: the corner with the right angle
//! gives way to the fourth one, the sum of the other two minus it, for every output.
//! Directions are compared in clip space, where a screen-aligned rectangle keeps its right
//! angle; corners share one W, as for the hardware's screen-space rectangles.

use super::*;

/// Vertex index: the first corner's guest index above these bits, the corner in bits 0-1
const CORNER_MASK: i32 = 3;
/// The rectangle's second triangle
const SECOND: i32 = 4;
const INDEX_SHIFT: i32 = 3;

/// Two triangles for each rectangle of `indices` (three corners each).
pub(crate) fn rectangle_corners(indices: &[u32]) -> Result<Vec<u32>, String> {
    let mut out = Vec::with_capacity(indices.len() * 2);
    for corners in indices.chunks_exact(3) {
        let first = corners[0];
        if first >= 1 << (31 - INDEX_SHIFT) || corners[1] != first + 1 || corners[2] != first + 2 {
            return Err("rectangle list without positions, its indices not in a row".into());
        }
        let base = first << INDEX_SHIFT;
        out.extend((0..3).map(|corner| base | corner));
        out.extend((0..3).map(|corner| base | SECOND as u32 | corner));
    }
    Ok(out)
}

/// A stage output completed for the fourth corner
#[derive(Clone, Copy)]
struct Output {
    variable: Id,
    ty: Id,
}

impl Builder {
    pub(super) fn completes_rectangles(&self) -> bool {
        self.stage == Stage::Vertex && self.patch & PATCH_RECTANGLE != 0
    }

    /// The entry point around the guest shader's function `guest`. Called once that function
    /// is emitted: its outputs are declared by then.
    pub(super) fn rectangle_entry(&mut self, guest: Id, function_type: Id) -> Instructions {
        let (int, boolean, void) = (self.int, self.boolean, self.void);
        debug_assert!(self.body.iter().next().is_none());
        let main = self.main;
        self.code(
            op::FUNCTION,
            &[void, main, value::FUNCTION_CONTROL_NONE, function_type],
        );
        let entry = self.m.id();
        self.label(entry);
        let packed = self.compute(op::LOAD, int, &[self.stage_interface.rectangle_index]);
        let [mask, second, shift, zero] =
            [CORNER_MASK, SECOND, INDEX_SHIFT, 0].map(|n| self.m.int_constant(n));
        let corner = self.compute(op::BITWISE_AND, int, &[packed, mask]);
        let first = self.compute(op::SHIFT_RIGHT_LOGICAL, int, &[packed, shift]);
        let flag = self.compute(op::BITWISE_AND, int, &[packed, second]);
        let is_second = self.compute(op::I_NOT_EQUAL, boolean, &[flag, zero]);
        let [completed, plain, merge] = [0; 3].map(|_| self.m.id());
        self.code(op::SELECTION_MERGE, &[merge, value::SELECTION_CONTROL_NONE]);
        self.code(op::BRANCH_CONDITIONAL, &[is_second, completed, plain]);

        self.label(plain);
        self.call_corner(guest, first, corner);
        self.code(op::BRANCH, &[merge]);

        self.label(completed);
        self.complete_corner(guest, first, corner);
        self.code(op::BRANCH, &[merge]);

        self.label(merge);
        self.code(op::RETURN, &[]);
        self.code(op::FUNCTION_END, &[]);
        std::mem::take(&mut self.body)
    }

    /// Runs the guest shader for guest vertex `first` + `corner`.
    fn call_corner(&mut self, guest: Id, first: Id, corner: Id) {
        let index = self.compute(op::I_ADD, self.int, &[first, corner]);
        self.code(op::STORE, &[self.stage_interface.vertex_index, index]);
        let result = self.m.id();
        let void = self.void;
        self.body.result(op::FUNCTION_CALL, void, result, &[guest]);
        // The call wrote the outputs: values loaded before it are stale.
        self.block_values.clear();
    }

    fn complete_corner(&mut self, guest: Id, first: Id, corner: Id) {
        let (float, boolean) = (self.float, self.boolean);
        let position = Output {
            variable: self.stage_interface.position,
            ty: self.vec4,
        };
        let mut outputs = vec![position];
        let interpolants = self.stage_interface.outputs;
        outputs.extend(interpolants.into_iter().flatten().map(|variable| Output {
            variable,
            ty: self.vec4,
        }));
        if let Some(variable) = self.stage_interface.clip_distance {
            let ty = self.stage_interface.clip_distances;
            outputs.push(Output { variable, ty });
        }
        let corners = [0, 1, 2].map(|k| {
            let k = self.m.int_constant(k);
            self.call_corner(guest, first, k);
            let load = |output: &Output| self.compute(op::LOAD, output.ty, &[output.variable]);
            outputs.iter().map(load).collect::<Vec<_>>()
        });

        // The right angle: the corner whose edges' dot product is the smallest
        let vec2 = self.m.vector(float, 2);
        let points = [0, 1, 2].map(|k: usize| {
            let p = corners[k][0];
            self.compute(op::VECTOR_SHUFFLE, vec2, &[p, p, 0, 1])
        });
        let dots = [0, 1, 2].map(|k: usize| {
            let edges = [1, 2]
                .map(|step| self.compute(op::F_SUB, vec2, &[points[(k + step) % 3], points[k]]));
            let dot = self.compute(op::DOT, float, &edges);
            self.glsl(float, glsl::F_ABS, &[dot])
        });
        let mut not_above = |a: usize, b: usize| {
            let above = self.compute(op::F_ORD_GREATER_THAN, boolean, &[dots[a], dots[b]]);
            self.compute(op::LOGICAL_NOT, boolean, &[above])
        };
        let (a, b, c) = (not_above(0, 1), not_above(0, 2), not_above(1, 2));
        let at_0 = self.compute(op::LOGICAL_AND, boolean, &[a, b]);
        let elsewhere = self.compute(op::LOGICAL_NOT, boolean, &[at_0]);
        let at_1 = self.compute(op::LOGICAL_AND, boolean, &[elsewhere, c]);

        let [is_0, is_1] = [0, 1].map(|k| {
            let k = self.m.int_constant(k);
            self.compute(op::I_EQUAL, boolean, &[corner, k])
        });
        // Whether this vertex is the corner to replace
        let at_2 = {
            let either = self.compute(op::LOGICAL_OR, boolean, &[at_0, at_1]);
            self.compute(op::LOGICAL_NOT, boolean, &[either])
        };
        let replaced = self.select(boolean, is_1, at_1, at_2);
        let replaced = self.select(boolean, is_0, at_0, replaced);

        for (n, output) in outputs.iter().enumerate() {
            let values = [0, 1, 2].map(|k: usize| corners[k][n]);
            let value = if output.ty == self.vec4 {
                self.corner_value(self.vec4, values, [at_0, at_1], [is_0, is_1], replaced)
            } else {
                let parts = [0, 1].map(|part| {
                    let values = values
                        .map(|array| self.compute(op::COMPOSITE_EXTRACT, float, &[array, part]));
                    self.corner_value(float, values, [at_0, at_1], [is_0, is_1], replaced)
                });
                self.compute(op::COMPOSITE_CONSTRUCT, output.ty, &parts)
            };
            self.code(op::STORE, &[output.variable, value]);
        }
    }

    /// This vertex's own value, or the fourth corner's where it is `replaced`
    fn corner_value(
        &mut self,
        ty: Id,
        [v0, v1, v2]: [Id; 3],
        [at_0, at_1]: [Id; 2],
        [is_0, is_1]: [Id; 2],
        replaced: Id,
    ) -> Id {
        let mut pick = |first: Id, second: Id, a: Id, b: Id, c: Id| {
            let rest = self.select(ty, second, b, c);
            self.select(ty, first, a, rest)
        };
        let own = pick(is_0, is_1, v0, v1, v2);
        // The two corners beside the right angle, and that corner
        let one = pick(at_0, at_1, v1, v0, v0);
        let other = pick(at_0, at_1, v2, v2, v1);
        let right = pick(at_0, at_1, v0, v1, v2);
        // Beside first: where a value is the same in all corners it stays exact
        let across = self.compute(op::F_SUB, ty, &[other, right]);
        let fourth = self.compute(op::F_ADD, ty, &[one, across]);
        self.select(ty, replaced, fourth, own)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rectangle_becomes_two_triangles_of_its_corners() {
        let list = rectangle_corners(&[4, 5, 6]).unwrap();
        assert_eq!(list, [32, 33, 34, 36, 37, 38]);
        assert!(rectangle_corners(&[4, 6, 5]).is_err());
        assert!(rectangle_corners(&[1 << 28, (1 << 28) + 1, (1 << 28) + 2]).is_err());
    }

    #[test]
    fn a_rectangle_entry_calls_the_guest_shader_for_its_corners() {
        for clip_unbiased_depth in [false, true] {
            let control = ControlConstants {
                patch: PATCH_RECTANGLE,
                clip_unbiased_depth,
                ..ControlConstants::default()
            };
            let words = &super::super::tests::VERTEX;
            let translated = translate(words, Stage::Vertex, 0, 0, 0, &control).unwrap();
            super::super::tests::validate(&translated.spirv);
            let calls = translated.spirv[5..]
                .iter()
                .filter(|&&word| word == (4 << 16) | u32::from(op::FUNCTION_CALL))
                .count();
            assert_eq!(calls, 4);
        }
    }
}
