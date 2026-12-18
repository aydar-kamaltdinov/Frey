// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Block-local SSA reuse and dead-result elimination for shader translation.

use std::collections::hash_map::Entry;

use frey_gpu::fast_hash::FastMap;

use crate::spirv::{op, Id, Instructions, Module};

type Instruction<'a> = (u16, &'a [u32]);

/// Keep common arithmetic keys inline. Arity matters even for zero operands.
#[derive(PartialEq, Eq, Hash)]
enum Operands {
    Unary(Id),
    Binary(Id, Id),
    Ternary(Id, Id, Id),
    // GLSL extended instructions include the import ID and operation number.
    Four([Id; 4]),
    Five([Id; 5]),
    // A vec4 shuffle has two source IDs and four selectors in 0..8.
    Shuffle(Id, Id, [u8; 4]),
    Other(Box<[u32]>),
}

impl From<&[u32]> for Operands {
    fn from(words: &[u32]) -> Self {
        match *words {
            [a] => Self::Unary(a),
            [a, b] => Self::Binary(a, b),
            [a, b, c] => Self::Ternary(a, b, c),
            [a, b, c, d] => Self::Four([a, b, c, d]),
            [a, b, c, d, e] => Self::Five([a, b, c, d, e]),
            [a, b, x, y, z, w] if (x | y | z | w) < 8 => {
                Self::Shuffle(a, b, [x as u8, y as u8, z as u8, w as u8])
            }
            _ => Self::Other(words.into()),
        }
    }
}

/// Values available only within the current block. At a new label their definitions may
/// no longer dominate, and the prologue is emitted before any body definitions.
#[derive(Default)]
pub(super) struct BlockValues {
    /// Channel reads, including lanes known when the vector was built.
    pub(super) components: FastMap<(Id, u32), Id>,
    /// Pure instructions keyed by opcode, result type and operands.
    computed: FastMap<(u16, Id, Operands), Id>,
    /// Relative uniform loads `c[index + a0]` keyed by `(a0_id, index)`.
    pub(super) relative_constants: FastMap<(Id, u32), Id>,
    /// Cached vector splat of the active lane mask.
    pub(super) active_bvec4: Option<Id>,
}

impl BlockValues {
    pub(super) fn clear(&mut self) {
        self.components.clear();
        self.computed.clear();
        self.relative_constants.clear();
        self.active_bvec4 = None;
    }

    pub(super) fn emit_result(
        &mut self,
        module: &mut Module,
        body: &mut Instructions,
        allow_reuse: bool,
        opcode: u16,
        result_type: Id,
        operands: &[u32],
    ) -> Id {
        let id = if allow_reuse && reusable(opcode, operands) {
            match self.computed.entry((opcode, result_type, operands.into())) {
                Entry::Occupied(value) => return *value.get(),
                Entry::Vacant(value) => *value.insert(module.id()),
            }
        } else {
            module.id()
        };
        body.result(opcode, result_type, id, operands);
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
pub(super) fn remove_unused<'a>(
    sections: &'a [Instructions],
    bound: Id,
) -> impl Iterator<Item = Instruction<'a>> {
    let mut function = Vec::with_capacity(sections.iter().map(|s| s.iter().len()).sum());
    let mut definitions = vec![usize::MAX; bound as usize];
    let mut pending = Vec::new();
    for (opcode, words) in sections.iter().flat_map(Instructions::iter) {
        let keep = words.len() < 2 || !removable(opcode, &words[2..]);
        if keep {
            pending.push(words);
        } else {
            definitions[words[1] as usize] = function.len();
        }
        function.push((opcode, words, keep));
    }
    while let Some(operands) = pending.pop() {
        for &operand in operands {
            let Some(def) = definitions.get_mut(operand as usize) else {
                continue;
            };
            if *def != usize::MAX {
                let (_, words, keep) = &mut function[std::mem::replace(def, usize::MAX)];
                *keep = true;
                // Result type and result ID are not inputs to the instruction.
                pending.push(&words[2..]);
            }
        }
    }
    function
        .into_iter()
        .filter_map(|(opcode, words, keep)| keep.then_some((opcode, words)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::glsl;

    fn remove_unused(code: Vec<(u16, Vec<u32>)>) -> Vec<(u16, Vec<u32>)> {
        let mut section = Instructions::default();
        for (opcode, words) in code {
            section.push(opcode, &words);
        }
        super::remove_unused(&[section], 64)
            .map(|(op, words)| (op, words.to_vec()))
            .collect()
    }

    const MODF: u32 = 35;

    #[test]
    fn extended_instruction_keys_include_arity_and_the_last_operand() {
        let key = |words: &[u32]| Operands::from(words);
        assert!(key(&[1, 2, 3, 0]) != key(&[1, 2, 3, 0, 0]));
        assert!(key(&[1, 2, 3, 4, 5]) != key(&[1, 2, 3, 4, 6]));
        assert!(key(&[1, 2, 3, 4, 5]) == key(&[1, 2, 3, 4, 5]));
    }

    #[test]
    fn shuffle_keys_preserve_both_sources_and_all_channel_bits() {
        let key = |a, b, w| Operands::from(&[a, b, 0, 1, 2, w][..]);
        assert!(matches!(key(10, 11, 7), Operands::Shuffle(..)));
        assert!(key(10, 11, 7) != key(10, 11, 3));
        assert!(key(10, 11, 7) != key(10, 12, 7));
        assert!(key(10, 11, 7) != key(10, 11, 263));
    }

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
