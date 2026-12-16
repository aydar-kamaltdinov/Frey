// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Open questions of the microcode: instruction bits and operand forms whose meaning the
//! reference documents (Mesa's a2xx headers and compiler, AMD's R600 ISA) leave undefined or
//! define differently from what the translation does. Each function looks at one instruction
//! and reports the questions it raises, so a run's log names the shaders that depend on an
//! unconfirmed reading the first time a title uses one (the list with the references' lines:
//! the "shader microcode vs. specifications" note of the project's notebook).
//!
//! Nothing here changes how an instruction is translated; a question goes away from this file
//! when its answer is confirmed and the translation follows it.

use super::ucode::{Alu, Cf, CfOpcode, Fetch, CONSTANT_SCALAR_FIRST, CONSTANT_SCALAR_LAST};

/// Vector opcodes with their own questions (`instr_vector_opc_t`)
const VECTOR_CUBE: u32 = 18;
const VECTOR_PREDICATE_PUSH_FIRST: u32 = 20;
const VECTOR_PREDICATE_PUSH_LAST: u32 = 23;
/// The scalar opcode of an instruction without a scalar operation
const SCALAR_NONE: u32 = 63;
/// RETAIN_PREV: with an empty write mask it is the "no scalar operation" filler
const SCALAR_RETAIN_PREVIOUS: u32 = 50;
/// A texture fetch's ARBITRARY_FILTER values that leave the fetch constant's in force (7) or
/// ask for none (0)
const ARBITRARY_FILTER_PLAIN: [u32; 2] = [0, 7];

/// Bit positions inside an instruction's 96 bits
const ALU_LOW_PRECISION: u32 = 7;
const ALU_SOURCE_REGISTER_BYTES: [(u32, u32); 3] =
    [(64 + 16, 64 + 31), (64 + 8, 64 + 30), (64, 64 + 29)];
const REGISTER_SELECT_IN_BYTE: u32 = 6;
const FETCH_SOURCE_RELATIVE: u32 = 11;
const FETCH_DEST_RELATIVE: u32 = 18;
const VERTEX_SIGNED_MODE: u32 = 32 + 14;
const TEXTURE_REGISTER_LOD_HIGH: u32 = 32 + 30;

/// The questions an ALU instruction raises. `source_count`: operands of its vector operation.
pub fn alu(alu: Alu, source_count: u32, mut ask: impl FnMut(&'static str)) {
    let scalar = alu.scalar_opcode();
    let scalar_active = scalar != SCALAR_NONE
        && !(scalar == SCALAR_RETAIN_PREVIOUS && alu.scalar_write_mask() == 0);
    let constant_scalar = (CONSTANT_SCALAR_FIRST..=CONSTANT_SCALAR_LAST).contains(&scalar);
    // Operands the instruction reads: the vector operation's, and source 3 for the scalar one
    let read =
        |number: u32| number <= source_count || (number == 3 && scalar_active && !constant_scalar);
    for (number, &(register_byte, select_bit)) in (1..).zip(&ALU_SOURCE_REGISTER_BYTES) {
        let temporary = alu.0.bit(select_bit);
        if read(number) && temporary && alu.0.bit(register_byte + REGISTER_SELECT_IN_BYTE) {
            ask("open question: ALU register operand with bit 6 set (srcN_reg_select; read as a plain register)");
        }
    }
    if alu.0.bit(ALU_LOW_PRECISION) {
        ask("open question: ALU low_precision_16b_fp bit set (ignored)");
    }
    // Settled for scalar_dest = 0: the console's compiler names the export in vector_dest alone
    // and leaves scalar_dest 0, also in instructions whose vector unit writes nothing (Gears of
    // War writes export1.x, .y and .z by three scalar EXP_IEEE; Forza Horizon 2 its alpha by
    // MAXs). Another export number in scalar_dest has not been seen.
    let scalar_export_elsewhere = alu.scalar_dest() != 0 && alu.scalar_dest() != alu.vector_dest();
    if alu.export() && scalar_active && alu.scalar_write_mask() != 0 && scalar_export_elsewhere {
        ask("open question: export with a nonzero scalar_dest != vector_dest (the scalar result goes to vector_dest)");
    }
    let vector = alu.vector_opcode();
    if vector == VECTOR_CUBE && alu.vector_clamp() {
        ask("open question: CUBEv with the clamp bit (the face id is clamped too)");
    }
    if (VECTOR_PREDICATE_PUSH_FIRST..=VECTOR_PREDICATE_PUSH_LAST).contains(&vector) {
        let differs = |number: u32| {
            let swizzle = alu.source(number).swizzle;
            // Relative swizzle: channel i reads (i + its 2 bits) & 3
            (swizzle & 3) != ((swizzle >> 6) + 3) & 3
        };
        if differs(1) || differs(2) {
            ask("open question: PRED_SET*_PUSHv operands differ in X and W (X is read)");
        }
    }
    // Settled: the negate bit of MUL/ADD/SUB_CONST negates the result (`constant_scalar` in the
    // translator has the evidence), so it raises no question.
    if read(3) && alu.third_constant_unaddressed() {
        ask("open question: a third constant operand beside a relative one (read without the index)");
    }
    if alu.relative_address() {
        ask("open question: constant indexed by a0 (an index outside 0..255 is clamped; the ISA reads NaN)");
    }
}

/// The questions a vertex fetch raises
pub fn vertex_fetch(fetch: Fetch, mut ask: impl FnMut(&'static str)) {
    if fetch.0.bit(FETCH_SOURCE_RELATIVE) || fetch.0.bit(FETCH_DEST_RELATIVE) {
        ask("open question: vertex fetch with src_reg_am / dst_reg_am set (ignored)");
    }
    if fetch.vertex_signed() && !fetch.vertex_integer() && fetch.0.bit(VERTEX_SIGNED_MODE) {
        ask("open question: vertex fetch signed_rf_mode_all = 1 (normalized as mode 0)");
    }
}

/// The questions a texture fetch raises
pub fn texture_fetch(fetch: Fetch, mut ask: impl FnMut(&'static str)) {
    if fetch.0.bit(FETCH_SOURCE_RELATIVE) || fetch.0.bit(FETCH_DEST_RELATIVE) {
        ask("open question: texture fetch with src_reg_am / dst_reg_am set (ignored)");
    }
    if fetch.0.bit(TEXTURE_REGISTER_LOD_HIGH) {
        ask("open question: texture fetch use_reg_lod's second bit set (ignored)");
    }
    if !ARBITRARY_FILTER_PLAIN.contains(&fetch.texture_arbitrary_filter()) {
        ask("open question: texture fetch ARBITRARY_FILTER set (ignored)");
    }
    if !fetch.texture_valid_only() {
        ask("open question: texture fetch with fetch_valid_only = 0 (no effect here)");
    }
    if fetch.texture_register_lod() && fetch.texture_computed_lod() {
        ask("open question: texture fetch with computed and register LOD (taken as their sum)");
    }
}

/// The questions a control flow clause raises
pub fn control_flow(clause: Cf, mut ask: impl FnMut(&'static str)) {
    let addressed = matches!(
        clause.opcode(),
        CfOpcode::Exec
            | CfOpcode::ExecEnd
            | CfOpcode::CondExec
            | CfOpcode::CondExecEnd
            | CfOpcode::CondPredExec
            | CfOpcode::CondPredExecEnd
            | CfOpcode::CondExecPredClean
            | CfOpcode::CondExecPredCleanEnd
            | CfOpcode::CondJmp
            | CfOpcode::LoopStart
            | CfOpcode::LoopEnd
    );
    if addressed && clause.absolute_address() {
        ask(
            "open question: control flow clause with address_mode = 1 (addresses read as absolute)",
        );
    }
}
