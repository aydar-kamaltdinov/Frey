// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Block-local SSA reuse and dead-result elimination for shader translation.

use std::collections::hash_map::Entry;

use frey_gpu::fast_hash::FastMap;

use crate::spirv::{op, Id, Module};

pub(super) type Instruction = (u16, Vec<u32>);

/// Values available only within the current block. At a new label their definitions may
/// no longer dominate, and the prologue is emitted before any body definitions.
#[derive(Default)]
pub(super) struct BlockValues {
    /// Swizzles and channel reads, by source value and channels.
    pub(super) shuffles: FastMap<(Id, [u32; 4]), Id>,
    pub(super) components: FastMap<(Id, u32), Id>,
    /// Pure instructions keyed by opcode, result type and operands.
    computed: FastMap<(u16, Id, Vec<u32>), Id>,
    /// Relative uniform loads `c[index + a0]` keyed by `(a0_id, index)`.
    pub(super) relative_constants: FastMap<(Id, u32), Id>,
    /// Cached vector splat of the active lane mask.
    pub(super) active_bvec4: Option<Id>,
}

impl BlockValues {
    pub(super) fn clear(&mut self) {
        self.shuffles.clear();
        self.components.clear();
        self.computed.clear();
        self.relative_constants.clear();
        self.active_bvec4 = None;
    }

    pub(super) fn emit_result(
        &mut self,
        module: &mut Module,
        body: &mut Vec<Instruction>,
        allow_reuse: bool,
        opcode: u16,
        result_type: Id,
        operands: &[u32],
    ) -> Id {
        let id = if allow_reuse && reusable(opcode, operands) {
            match self
                .computed
                .entry((opcode, result_type, operands.to_vec()))
            {
                Entry::Occupied(value) => return *value.get(),
                Entry::Vacant(value) => *value.insert(module.id()),
            }
        } else {
            module.id()
        };
        let mut words = Vec::with_capacity(2 + operands.len());
        words.extend_from_slice(&[result_type, id]);
        words.extend_from_slice(operands);
        body.push((opcode, words));
        id
    }
}

/// Whether a repeat of the instruction in the same block gives the same value: no memory,
/// side effects, derivatives or cross-invocation operations
fn reusable(opcode: u16, operands: &[u32]) -> bool {
    match opcode {
        op::VECTOR_SHUFFLE
        | op::COMPOSITE_CONSTRUCT
        | op::COMPOSITE_EXTRACT
        | op::COMPOSITE_INSERT
        | op::VECTOR_EXTRACT_DYNAMIC
        | op::CONVERT_F_TO_U
        | op::CONVERT_F_TO_S
        | op::CONVERT_S_TO_F
        | op::CONVERT_U_TO_F
        | op::BITCAST
        | op::S_NEGATE
        | op::F_NEGATE
        | op::I_ADD
        | op::I_SUB
        | op::I_MUL
        | op::F_ADD
        | op::F_SUB
        | op::F_MUL
        | op::F_DIV
        | op::DOT
        | op::VECTOR_TIMES_SCALAR
        | op::IS_NAN
        | op::LOGICAL_NOT_EQUAL
        | op::LOGICAL_OR
        | op::LOGICAL_AND
        | op::LOGICAL_NOT
        | op::SELECT
        | op::I_EQUAL
        | op::I_NOT_EQUAL
        | op::U_GREATER_THAN
        | op::S_GREATER_THAN
        | op::U_GREATER_THAN_EQUAL
        | op::S_GREATER_THAN_EQUAL
        | op::U_LESS_THAN
        | op::S_LESS_THAN
        | op::U_LESS_THAN_EQUAL
        | op::S_LESS_THAN_EQUAL
        | op::F_ORD_EQUAL
        | op::F_ORD_NOT_EQUAL
        | op::F_ORD_GREATER_THAN
        | op::F_ORD_GREATER_THAN_EQUAL
        | op::F_ORD_LESS_THAN_EQUAL
        | op::ANY
        | op::SHIFT_RIGHT_LOGICAL
        | op::SHIFT_RIGHT_ARITHMETIC
        | op::SHIFT_LEFT_LOGICAL
        | op::BITWISE_OR
        | op::BITWISE_XOR
        | op::BITWISE_AND
        | op::NOT
        | op::BIT_FIELD_INSERT
        | op::BIT_FIELD_S_EXTRACT
        | op::BIT_FIELD_U_EXTRACT
        | op::ACCESS_CHAIN => true,
        // GLSL.std.450 functions of values only (not Modf/Frexp's out pointers, not the
        // InterpolateAt* reads of an input)
        op::EXT_INST => !matches!(operands.get(1), Some(35 | 51 | 76 | 77 | 78)),
        _ => false,
    }
}

/// Whether removing the instruction when nothing reads its result changes nothing: values,
/// reads of memory and images (not writes, calls, atomics, control flow or kills)
fn removable(opcode: u16, operands: &[u32]) -> bool {
    reusable(opcode, operands)
        || matches!(
            opcode,
            op::LOAD
                | op::ACCESS_CHAIN
                | op::COPY_OBJECT
                | op::IMAGE
                | op::IMAGE_QUERY_SIZE_LOD
                | op::IMAGE_SAMPLE_IMPLICIT_LOD
                | op::IMAGE_SAMPLE_EXPLICIT_LOD
                | op::IMAGE_FETCH
                | op::DPDX
                | op::DPDY
                | op::PHI
        )
}

/// Trace operands from side effects through dense module IDs. Each definition enters the
/// worklist at most once, including loop-carried Phi inputs. As before, literal operands
/// aliasing an ID conservatively keep that value. Never size the table from an operand.
pub(super) fn remove_unused(mut function: Vec<Instruction>, bound: Id) -> Vec<Instruction> {
    let mut definitions = vec![usize::MAX; bound as usize];
    let mut live = vec![false; function.len()];
    let mut pending = Vec::new();
    for (i, (opcode, words)) in function.iter().enumerate() {
        if words.len() >= 2 && removable(*opcode, &words[2..]) {
            definitions[words[1] as usize] = i;
        } else {
            pending.push((i, 0));
        }
    }
    while let Some((i, prefix)) = pending.pop() {
        live[i] = true;
        for &operand in &function[i].1[prefix..] {
            if let Some(def) = definitions.get_mut(operand as usize) {
                if *def != usize::MAX {
                    pending.push((std::mem::replace(def, usize::MAX), 2));
                }
            }
        }
    }
    let mut keep = live.into_iter();
    function.retain(|_| keep.next().unwrap());
    function
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::glsl;

    fn remove_unused(code: Vec<Instruction>) -> Vec<Instruction> {
        super::remove_unused(code, 64)
    }

    const MODF: u32 = 35;

    #[test]
    fn nested_back_edges_keep_only_the_live_cycle() {
        let outer = (op::PHI, vec![1, 10, 2, 20, 11, 21]);
        let inner = (op::PHI, vec![1, 11, 10, 22, 12, 23]);
        let add = (op::F_ADD, vec![1, 12, 11, 3]);
        let store = (op::STORE, vec![30, 10]);
        let live = vec![outer, inner, add, store];
        let mut code = live.clone();
        code.push((op::PHI, vec![1, 13, 14, 20, 2, 21]));
        code.push((op::F_ADD, vec![1, 14, 13, 3]));
        assert_eq!(remove_unused(code), live);
    }

    #[test]
    fn unused_glsl_sqrt_is_removed_when_its_result_id_matches_modf() {
        let sqrt = (op::EXT_INST, vec![1, MODF, 2, glsl::SQRT, 3]);
        assert!(remove_unused(vec![sqrt]).is_empty());
    }

    #[test]
    fn unused_glsl_modf_keeps_its_pointer_write() {
        let modf = (op::EXT_INST, vec![1, 6, 2, MODF, 3, 4]);
        assert_eq!(remove_unused(vec![modf.clone()]), vec![modf]);
    }

    #[test]
    fn dead_phi_drops_operand_subtree_while_live_loop_phi_keeps_back_edge() {
        let dead_add = (op::F_ADD, vec![1, 10, 2, 3]);
        let dead_phi = (op::PHI, vec![1, 11, 10, 20, 2, 21]);
        assert!(remove_unused(vec![dead_add, dead_phi]).is_empty());

        let live_phi = (op::PHI, vec![1, 12, 13, 20, 2, 21]);
        let back_edge_add = (op::F_ADD, vec![1, 13, 12, 3]);
        let store = (op::STORE, vec![30, 12]);
        assert_eq!(
            remove_unused(vec![live_phi.clone(), back_edge_add.clone(), store.clone()]),
            vec![live_phi, back_edge_add, store]
        );
    }
}
