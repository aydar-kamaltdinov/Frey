// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Xenos shader microcode → SPIR-V (Obsidian "Frey/10 GPU Xenos").
//!
//! Semantics, by source:
//! - Layout: Mesa freedreno `instr-a2xx.h` (`frey_gpu::shader::ucode`).
//! - ALU: a vector and a scalar operation per instruction, both reading their sources before
//!   either writes. 3-source vector ops: `src1 * src2 + src3` (MULADD; Mesa's listings of NFS
//!   blur shaders accumulate this way), conditionals compare src1 with 0: CNDE/CNDGTE/CNDGT =
//!   (src1 cmp 0) ? src2 : src3 (Mesa `ir2_nir.c` lays fcsel and fsign out so). Scalar
//!   operations read the swizzled src3: one operand from W, two from Z and W (Mesa
//!   `ir2_assemble.c`: "hardware seems to take from W" / "from ZW"); `PREV` is the previous
//!   scalar result.
//! - Swizzles: per channel, (source channel - destination channel) mod 4.
//! - Exports: VS 62 = position, 63 = point size, 0-15 = interpolants; PS 0-3 = colors. The pixel
//!   shader receives interpolant n in register n (Mesa `fd2_program.c` links that way).
//! - Vertex fetch: index from a register (R0.x holds the vertex index, as a float), stride and
//!   offset in words from the instruction, the buffer from a fetch constant. The renderer uploads
//!   each fetch constant's buffer with its endianness applied; the shader reads native words.
//!
//! Interface with the renderer:
//! - set 0, binding 0: uniform block, 512 vec4 float constants (VS 0-255, PS 256-511)
//!   followed by alpha-test state and one texture exponent gain per fetch constant (VS/PS shared)
//! - set 0, binding 1: storage buffer of vertex words (VS)
//! - set 0, binding 2: storage buffer of the vertex cache (slots named by [`SLOTS_IN_CACHE_SHIFT`])
//! - set 0, binding 2 + n: sampler2D of the n-th texture the shader uses ([`Translated::textures`])
//! - push constants (VS, [`PUSH_BYTES`]): vec4 (Ax, Bx, Ay, By), vec4 (Az, Bz, xy as is, z as is),
//!   uvec4 slots[2], vec4 (point size in pixels, polygon offset added to the depth, unused ×2). Vulkan clip x = ndc * w with ndc = (x / w or x) * Ax + Bx (same for y, z).
//!
//! What is not translated yet fails with a reason (the draw is dropped and reported once).

use frey_gpu::fast_hash::FastMap;
use frey_gpu::shader::disasm::Stage;
use frey_gpu::shader::questions;
use frey_gpu::shader::ucode::*;

use crate::constant_blocks::VECTOR_WORDS;
use crate::sampler_cache::{self, SamplerOverride, TextureBinding};
use crate::shader_analysis::FETCH_GET_WEIGHTS;
pub use crate::shader_analysis::{
    control_constants_used, texture_constants_used, ControlConstants, DepthOutput,
    TEXTURE_CONSTANTS,
};
use crate::shader_analysis::{
    RuntimeFlags, RuntimeLoops, LOOP_COUNTS_PER_WORD, STAGE_BOOLS, STAGE_LOOPS,
};
use crate::spirv::{glsl, op, value, Id, Instructions, Module};
use interface::StageInterface;
use optimize::{BlockValues, Function};
use registers::{relative_register, relative_registers, StateRegister};

mod alu;
mod constants;
use constants::{ConstantAddress, ConstantReads, UniformBlock};
mod clauses;
mod dot4;
mod epilogue;
mod exec;
mod flow;
use flow::{Condition, Reach, SkipKnown};
mod decoded;
mod fetch;
pub(crate) use decoded::DecodedShader;
use decoded::Jumps;
mod inspect;
mod interface;
mod loops;
mod optimize;
mod predicate_runs;
mod prologue;
mod reciprocals;
mod rectangle;
pub(crate) use rectangle::rectangle_corners;
mod registers;
mod vertex;
pub(crate) use vertex::vertex_binding;

pub(crate) use inspect::inspect_interface;
pub(crate) use loops::loop_count_can_vary;
#[cfg(test)]
mod predication_tests;
#[cfg(test)]
mod vertex_test;

pub const BINDING_CONSTANTS: u32 = 0;
pub const BINDING_VERTICES: u32 = 1;
/// Set 0: the renderer's vertex buffer cache, words kept across submissions
pub const BINDING_VERTEX_CACHE: u32 = 2;
/// Debugging (`FREY_PS_TRACE`, `FREY_VS_TRACE`): the trace buffer, { uint count; uint words[] },
/// set 0
pub const BINDING_TRACE: u32 = 3;
/// Trace records: header (instruction address << 8 | register, `TRACE_EXPORT` + n for export
/// n), the invocation (vertex index; 0 for the pixel), then the value's 4 floats
pub const TRACE_RECORD_WORDS: u32 = 6;
/// Trace header register of an export (`TRACE_RECORD_WORDS`)
pub const TRACE_EXPORT: u32 = 0x80;
/// Words of the trace buffer (records stop before its end)
pub const TRACE_WORDS: u32 = 1 << 20;
/// Vertex flag bit `SLOTS_IN_CACHE_SHIFT + slot` (`VERTEX_FLAGS_PUSH_OFFSET`): vertex slot
/// `slot` reads the vertex cache buffer, without it the upload buffer. The slot's base is
/// apart from it, a word offset in that buffer taken modulo 2^32: a copy that leaves out the
/// first words of a vertex buffer has its base that many words before the copy, below zero
/// when the copy lies near the buffer's start (`VulkanRenderer::upload_vertex_words`). The
/// top `VERTEX_SLOTS` bits of the word.
pub const SLOTS_IN_CACHE_SHIFT: u32 = u32::BITS - VERTEX_SLOTS as u32;
pub const BINDING_FIRST_TEXTURE: u32 = 2;
/// Descriptor sets: 0 holds the constants and vertices, 1 the textures (bound separately:
/// textures change less often than the constant block's offset)
pub const TEXTURE_SET: u32 = 1;
/// One descriptor set, disjoint ranges. Pixel shaders may use all 16
/// even when a vertex shader samples animation data in the same draw.
pub const PIXEL_TEXTURES: u32 = 16;
pub const VERTEX_TEXTURE_FIRST: u32 = PIXEL_TEXTURES;
pub const VERTEX_TEXTURES: u32 = 4;
pub(crate) const TEXTURE_BINDINGS: u32 = VERTEX_TEXTURE_FIRST + VERTEX_TEXTURES;
/// Float constants of one stage; pixel shader constants follow the vertex shader's
pub const STAGE_CONSTANTS: u32 = 256;
pub const CONSTANT_VECTORS: u32 = 2 * STAGE_CONSTANTS;
/// RB_COLORCONTROL ALPHA_FUNC when the test is disabled or always passes.
pub(crate) const ALPHA_FUNCTION_ALWAYS: u32 = 7;
/// After the constants: the vertex stage's bool constants (0-127), a bit each (`RuntimeFlags`)
pub const VERTEX_FLAGS_VECTOR: u32 = CONSTANT_VECTORS;
/// The vertex stage's loop counts (loop constants 0-15), a byte each (`RuntimeLoops`)
pub const VERTEX_LOOPS_VECTOR: u32 = VERTEX_FLAGS_VECTOR + 1;
/// Texture fetch constants shared by both stages. The runtime gains follow the loop counts:
/// each sampled component is multiplied by 2^EXP_ADJUST, except descriptor-swizzled 0/1.
pub const TEXTURE_GAIN_FIRST: u32 = VERTEX_LOOPS_VECTOR + 1;
/// Vectors of the vertex / interpreter uniform block (set 0, binding 0)
pub const UNIFORM_VECTORS: u32 = TEXTURE_GAIN_FIRST + TEXTURE_CONSTANTS;
/// Set 0, binding 5: pixel stage uniform block (alpha test, texture gains, pixel float constants)
/// bound at its own dynamic offset so vertex-only and pixel-only constant updates stay separate.
pub const BINDING_PIXEL_CONSTANTS: u32 = 5;
/// The transform feedback buffer positions are captured into (`ControlConstants::capture_position`)
pub const POSITION_CAPTURE_BUFFER: u32 = 0;
/// Bytes a captured vertex takes: its position, a vec4
pub const POSITION_CAPTURE_STRIDE: u32 = 16;
pub const PIXEL_ALPHA_TEST_VECTOR: u32 = 0;
/// Per-target `RB_COLOR_INFO.COLOR_EXP_BIAS` write scales (`2^bias` for targets 0..3)
pub const PIXEL_COLOR_BIAS_VECTOR: u32 = 1;
/// The pixel stage's bool constants (128-255), a bit each (`RuntimeFlags`)
pub const PIXEL_FLAGS_VECTOR: u32 = 2;
/// The pixel stage's loop counts (loop constants 16-31), a byte each (`RuntimeLoops`)
pub const PIXEL_LOOPS_VECTOR: u32 = PIXEL_FLAGS_VECTOR + 1;
pub const PIXEL_TEXTURE_GAIN_FIRST: u32 = PIXEL_LOOPS_VECTOR + 1;
pub const PIXEL_STAGE_FIRST: u32 = PIXEL_TEXTURE_GAIN_FIRST + TEXTURE_CONSTANTS;
pub const PIXEL_UNIFORM_VECTORS: u32 = PIXEL_STAGE_FIRST + STAGE_CONSTANTS;
/// Minimal no-op Xenos pixel shader (`EXECEND ADDR(0) CNT(0); NOP`) used when a depth-only draw
/// has `SQ_PROGRAM_CNTL.PS_EXPORT_MODE == 0` (`SetPixelShader(NULL)`), preventing a stale
/// previous pixel shader's `KILL` instructions from discarding depth/stencil fragments.
pub const NULL_PIXEL_SHADER: [u32; 3] = [0x0000_0000, 0x0000_2000, 0x0000_0000];
/// Vertex buffers (fetch constants) one shader may use
pub const VERTEX_SLOTS: usize = 8;
/// Memory export (eA = export 32, eM0-eM4 = exports 33-37, after ALLOC Memory): a
/// shader that exports to memory writes records of `MEMEXPORT_RECORD_WORDS` words (eA's x, y
/// and z as they were at that write, n of eMn in place of eA.w, then the four data words, as
/// bits; eMn goes to element index + n) into the upload buffer
/// from the word offset in push-constant slot `MEMEXPORT_SLOT`: record (invocation × records per
/// invocation + k) for the shader's k-th eM write in program order
/// (`Translated::memexport_records`). A vertex shader's invocation is its vertex index, a pixel
/// shader's its place in rows of `MEMEXPORT_ROW_SLOT` pixels (UFC Undisputed 3 compresses its
/// fighters' skin to DXT5 so). Pixels drawn twice by one draw keep the later record.
/// A shader may set eA again and write eM0-eM3 once more (Gears of War 3's GPU memory copy:
/// two groups of four 8-byte elements a vertex); numbered by eM index the second group took
/// the first one's records and half of every copy was lost. The renderer writes the records
/// into memory after the draw (`Translated::memexport`)
pub const MEMEXPORT_SLOT: usize = VERTEX_SLOTS - 1;
/// Push-constant slot of the pixels in a row of a pixel shader's export records
pub const MEMEXPORT_ROW_SLOT: usize = VERTEX_SLOTS - 2;
pub const MEMEXPORT_RECORD_WORDS: u32 = 8;
/// eM exports there are (eM0-eM4)
pub const MEMEXPORT_DATA: u32 = 5;
/// eM writes one shader may make (in program order, after unrolling)
pub const MEMEXPORT_RECORDS_MAX: u32 = 64;
pub(crate) const EXPORT_ADDRESS: u32 = 32;
pub(crate) const EXPORT_DATA_FIRST: u32 = 33;
pub(crate) const EXPORT_DATA_LAST: u32 = EXPORT_DATA_FIRST + MEMEXPORT_DATA - 1;
pub const PUSH_BYTES: u32 = 80;
/// Byte offset of the vertex flags (member 4's last word): the top bits name the vertex
/// slots read from the vertex cache (`SLOTS_IN_CACHE_SHIFT`).
pub const VERTEX_FLAGS_PUSH_OFFSET: usize = PUSH_BYTES as usize + 12;
/// Member and component of the vertex flags in the push constant block
const VERTEX_FLAGS_MEMBER: i32 = 4;
const ROUND_MODE_COMPONENT: u32 = 2;
const VERTEX_FLAGS_COMPONENT: u32 = 3;
/// Byte offset in push constants of the unshifted Xenos viewport (`vport`, member 5) and
/// `PA_SU_VTX_CNTL` subpixel quantization parameters (`su_vtx`, member 6).
pub const VPORT_PUSH_OFFSET: usize = 96;
/// Guard-band coordinate bound for pre-window-offset fixed-point X/Y quantization (AMD Radeon
/// R6xx 3D Register Reference Guide, PA_SC_WINDOW_OFFSET / PA_SU_VTX_CNTL; Vulkan 1.0 §27.6
/// guaranteed `viewportBoundsRange` [-8192, 8191]).
const GUARD_BAND_LIMIT: f32 = 8192.0;
/// Registers a shader addresses (6-bit fields)
const REGISTERS: u32 = 64;
pub const INTERPOLANTS: u32 = 16;
pub const COLOR_TARGETS: u32 = 4;

pub(crate) const EXPORT_POSITION: u32 = 62;
const EXPORT_POINT_SIZE: u32 = 63;
/// Pixel shader export of the fragment's depth (its X; the vertex shader's 62 and 63 are
/// position and point size). Gears of War writes it in ~250k draws a minute.
const EXPORT_DEPTH: u32 = 61;
/// Mini fetch flag (gpu-005 `is_mini`). The inherited index is visible in Halo 4
/// when a mini fetch overwrites the index register in the middle of a matrix.
pub(crate) const VERTEX_FETCH_MINI_BIT: u32 = 32 + 30;

/// a2xx_sq_surfaceformat values the vertex fetch converts
pub mod format {
    pub const K_8_8_8_8: u32 = 6;
    pub const K_2_10_10_10: u32 = 7;
    pub const K_10_11_11: u32 = 16;
    pub const K_11_11_10: u32 = 17;
    pub const K_16_16: u32 = 25;
    pub const K_16_16_16_16: u32 = 26;
    pub const K_16_16_FLOAT: u32 = 31;
    pub const K_16_16_16_16_FLOAT: u32 = 32;
    pub const K_32: u32 = 33;
    pub const K_32_32: u32 = 34;
    pub const K_32_32_32_32: u32 = 35;
    pub const K_32_FLOAT: u32 = 36;
    pub const K_32_32_FLOAT: u32 = 37;
    pub const K_32_32_32_32_FLOAT: u32 = 38;
    pub const K_32_32_32_FLOAT: u32 = 57;
}

type PackedFields = &'static [(u32, u32, u32)];

/// How a packed vertex format lays out its components: (word, bit offset, bits) each, from
/// the least significant bits (component 0 lowest, as FMT_8_8_8_8 reads), and whether the
/// fields are half floats.
pub(crate) fn packed_layout(format: u32) -> Option<(PackedFields, bool)> {
    use format::*;
    let fields: &[_] = match format {
        K_8_8_8_8 => &[(0, 0, 8), (0, 8, 8), (0, 16, 8), (0, 24, 8)],
        K_2_10_10_10 => &[(0, 0, 10), (0, 10, 10), (0, 20, 10), (0, 30, 2)],
        // Like 2:10:10:10, assumed named from the high field (Fable II normals).
        K_10_11_11 => &[(0, 0, 11), (0, 11, 11), (0, 22, 10)],
        K_11_11_10 => &[(0, 0, 10), (0, 10, 11), (0, 21, 11)],
        K_16_16 | K_16_16_FLOAT => &[(0, 0, 16), (0, 16, 16)],
        K_16_16_16_16 | K_16_16_16_16_FLOAT => &[(0, 0, 16), (0, 16, 16), (1, 0, 16), (1, 16, 16)],
        K_32 => &[(0, 0, 32)],
        K_32_32 => &[(0, 0, 32), (1, 0, 32)],
        K_32_32_32_32 => &[(0, 0, 32), (1, 0, 32), (2, 0, 32), (3, 0, 32)],
        _ => return None,
    };
    Some((
        fields,
        matches!(format, K_16_16_FLOAT | K_16_16_16_16_FLOAT),
    ))
}

/// The scalar opcode of ALU instructions without a scalar operation
const SCALAR_NONE: u32 = 63;
/// TEX_SET_TEX_LOD (instr_fetch_opc_t)
const FETCH_SET_TEXTURE_LOD: u32 = 24;
/// TEX_GET_GRADIENTS (instr_fetch_opc_t)
const FETCH_GET_GRADIENTS: u32 = 18;
/// PRED_SETEs .. PRED_SETGTEs: compare the operand with 0
const PREDICATE_SET_FIRST: u32 = 27;
const PREDICATE_SET_LAST: u32 = 30;
/// MUL_CONST_0 .. SUB_CONST_1 (`constant_scalar`)
/// RETAIN_PREV: writes its operand, leaves PS unchanged
const RETAIN_PREVIOUS: u32 = 50;
/// Vector MUL
const VECTOR_MUL: u32 = 1;
/// MOVAs / MOVA_FLOORs: the operand rounded (to nearest / down) into the address register a0
const MOVE_ADDRESS: u32 = 23;
const MOVE_ADDRESS_FLOOR: u32 = 24;
/// a0's range (AMD R600 ISA, MOVA)
const ADDRESS_MIN: i32 = -256;
const ADDRESS_MAX: i32 = 255;
/// PRED_SET_INVs, PRED_SET_CLRs, PRED_SET_RESTOREs (AMD R600 ISA, same family)
const PREDICATE_INVERT: u32 = 31;
const PREDICATE_POP: u32 = 32;
const PREDICATE_CLEAR: u32 = 33;
const PREDICATE_RESTORE: u32 = 34;
/// PRED_SETE_PUSHv .. PRED_SETGTE_PUSHv
const PREDICATE_PUSH_FIRST: u32 = 20;
const PREDICATE_PUSH_LAST: u32 = 23;
/// KILLEv .. KILLNEv
const VECTOR_KILL_FIRST: u32 = 24;
const VECTOR_KILL_LAST: u32 = 27;
/// KILLEs .. KILLONEs
const SCALAR_KILL_FIRST: u32 = 35;
const SCALAR_KILL_LAST: u32 = 39;
/// ADDs, MULs, MAXs, MINs, SUBs: the scalar operations of two operands (src3's x and w)
const SCALAR_ADD: u32 = 0;
const SCALAR_MULTIPLY: u32 = 2;
const SCALAR_MAX: u32 = 5;
const SCALAR_MIN: u32 = 6;
const SCALAR_SUBTRACT: u32 = 25;
/// SETGTs: 1.0 when the operand is greater than 0.0
const SCALAR_SET_GREATER: u32 = 8;
/// MUL_PREV2s: not translated
const SCALAR_MULTIPLY_PREVIOUS_TWICE: u32 = 4;
/// SQRT_IEEE: the last of the scalar operations numbered from 0 the translator handles
const SCALAR_SQUARE_ROOT: u32 = 40;
/// SIN: SIN, COS and RETAIN_PREV follow
const SCALAR_SINE: u32 = 48;

/// Whether `scalar_operation` translates scalar `opcode` (the constant operations, 42-47, are
/// translated apart: `CONSTANT_SCALAR_FIRST`). Shared with interface inspection.
pub(super) fn scalar_operation_translated(opcode: u32) -> bool {
    opcode != SCALAR_MULTIPLY_PREVIOUS_TWICE
        && (opcode <= SCALAR_SQUARE_ROOT || (SCALAR_SINE..=RETAIN_PREVIOUS).contains(&opcode))
}

/// DSTv: Direct3D's distance vector, (1, a.y * b.y, a.z, b.w) (Direct3D 9 shader reference,
/// `dst`: dest.x = 1, dest.y = src0.y * src1.y, dest.z = src0.z, dest.w = src1.w)
const VECTOR_DISTANCE: u32 = 28;

/// Whether `vector_operation` translates vector `opcode`: all up to the kills, and DSTv
pub(super) fn vector_operation_translated(opcode: u32) -> bool {
    opcode <= VECTOR_DISTANCE
}

/// Whether scalar `opcode` reads two channels of its source (x and w) rather than w alone
pub(super) fn scalar_reads_two_channels(opcode: u32) -> bool {
    matches!(
        opcode,
        SCALAR_ADD | SCALAR_MULTIPLY | SCALAR_MAX | SCALAR_MIN | SCALAR_SUBTRACT
    )
}

/// Whether vector `opcode` is a kill (it acts with no channel written)
pub(super) fn is_vector_kill(opcode: u32) -> bool {
    (VECTOR_KILL_FIRST..=VECTOR_KILL_LAST).contains(&opcode)
}

/// Whether scalar `opcode` is a kill
pub(super) fn is_scalar_kill(opcode: u32) -> bool {
    (SCALAR_KILL_FIRST..=SCALAR_KILL_LAST).contains(&opcode)
}

/// Whether either unit of `alu` can discard the pixel
pub(crate) fn discards(alu: Alu) -> bool {
    (VECTOR_KILL_FIRST..=VECTOR_KILL_LAST).contains(&alu.vector_opcode())
        || is_scalar_kill(alu.scalar_opcode())
}
thread_local! {
    /// Whether the shader being translated is the one FREY_PS_SHOW_HASH names (set by the
    /// renderer around `translate`)
    pub static SHOW_THIS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether the vertex shader being translated is the one FREY_VS_CAPTURE names (set by the
    /// renderer around `translate`)
    pub static CAPTURE_THIS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Debugging (env FREY_VS_CAPTURE=<vertex shader hash prefix>): eA.x of the memory-export
/// records that carry a vertex's raw position (eM0) and its clip position (eM1) instead of
/// memory data; the renderer prints them (`VS_CAPTURE_MARKER`, eA.y = the vertex index)
pub const VS_CAPTURE_MARKER: u32 = 0xCAFE;

/// A translated shader and what the renderer must bind for it.
#[derive(Clone, Debug)]
pub struct Translated {
    pub spirv: Vec<u32>,
    /// Vertex fetch constant numbers, in slot order (push constant slot bases)
    pub vertex_slots: Vec<u32>,
    /// Per slot: words read per vertex (largest stride, and offset + size of any fetch);
    /// `WHOLE_BUFFER` when the shader computes the index (the whole fetch constant's buffer)
    pub vertex_words: Vec<u32>,
    /// Per slot: the stride in words the shader indexes with
    pub vertex_strides: Vec<u32>,
    /// Per slot: that stride when every fetch of the slot indexes with it by the vertex's own
    /// index, else 0. A draw then reads no word below its lowest index times the stride, and
    /// a copy made for the draw alone may start there (`VulkanRenderer::upload_vertex_words`)
    pub vertex_range_strides: Vec<u32>,
    /// Per slot: the index the shader computes for its fetches of the slot, when they all use
    /// one that can be bounded for a draw (`crate::vertex_index_reach`); such a slot's
    /// `vertex_words` is `WHOLE_BUFFER`
    pub vertex_computed: Vec<Option<ComputedFetch>>,
    /// The first non-colour vertex fetch (usually the position): slot and word offset
    pub position_fetch: Option<(usize, u32)>,
    /// That fetch's vertex format (`format`)
    pub position_format: u32,
    /// Whether that fetch's integer components are signed (rectangle completion)
    pub position_signed: bool,
    /// Whether that fetch's index is one the shader computed, not the vertex index itself: the
    /// draw's vertices then say nothing about which buffer elements it reads (Gears of War 3's
    /// quads fetch at C252.x + index × C253.x)
    pub position_index_computed: bool,
    /// Texture fetch constant numbers, in binding order
    pub textures: Vec<u32>,
    /// Actual descriptor bindings, ordered within this shader stage.
    pub(crate) texture_bindings: Vec<TextureBinding>,
    pub(crate) sampler_mode: SamplerMode,
    /// Bitmask of texture fetch constants (`0..32`) sampled by this shader
    pub texture_mask: u32,
    /// VS: interpolants written (bit n = export n)
    pub interpolants: u32,
    /// PS: color targets written
    pub colors: u32,
    /// Constants the shader reads: its stage's highest index + 1 (indices are static)
    pub constants: u32,
    /// Bitmask of constant vectors (`0..256`) read by this stage (all ones with relative addressing)
    pub constants_used: [u64; 4],
    /// The constant vectors it reads, as runs (first, count): all of the stage's with
    /// relative addressing. Only these are written into a draw's constant block, at their
    /// own places (the shader reads no other): a shader reading c0-c3 and c220 had all 221
    /// written, ~865 words a stage in Fable II's crowd
    pub constant_runs: Vec<(u32, u32)>,
    /// Exports to memory (`MEMEXPORT_SLOT`)
    pub memexport: bool,
    /// Memory export records each vertex or pixel writes (its eM writes, `MEMEXPORT_SLOT`)
    pub memexport_records: u32,
    /// VS: a hardware tessellated patch's evaluation stage (`PATCH_HARDWARE`)
    pub tessellated: bool,
    /// What the translation leaves out or approximates (instructions, instruction fields), for
    /// the renderer's report
    pub notes: Vec<&'static str>,
    /// Bool constants the shader reads from its constant block (its stage's 128, a bit each)
    pub flags: [u32; 4],
    /// Bytes of the stage's loop count vector it reads (`RuntimeLoops`)
    pub loop_counts: [u32; VECTOR_WORDS],
}

impl Translated {
    /// The first field of what the renderer binds and reports for a shader (all but its
    /// SPIR-V) in which `self` and `other` differ, by name; None when they agree. Notes count:
    /// the GPU thread reports the inspected ones, so a translation approximating more would
    /// otherwise go unreported
    pub fn interface_difference(&self, other: &Translated) -> Option<&'static str> {
        let fields = [
            ("vertex slots", self.vertex_slots == other.vertex_slots),
            ("vertex words", self.vertex_words == other.vertex_words),
            (
                "vertex strides",
                self.vertex_strides == other.vertex_strides,
            ),
            (
                "vertex range strides",
                self.vertex_range_strides == other.vertex_range_strides,
            ),
            (
                "vertex computed",
                self.vertex_computed == other.vertex_computed,
            ),
            (
                "position fetch",
                self.position_fetch == other.position_fetch,
            ),
            (
                "position format",
                self.position_format == other.position_format,
            ),
            (
                "position signed",
                self.position_signed == other.position_signed,
            ),
            (
                "position index computed",
                self.position_index_computed == other.position_index_computed,
            ),
            ("textures", self.textures == other.textures),
            ("sampler mode", self.sampler_mode == other.sampler_mode),
            (
                "texture bindings",
                self.texture_bindings == other.texture_bindings,
            ),
            ("texture mask", self.texture_mask == other.texture_mask),
            ("interpolants", self.interpolants == other.interpolants),
            ("colors", self.colors == other.colors),
            ("constants", self.constants == other.constants),
            (
                "constants used",
                self.constants_used == other.constants_used,
            ),
            ("constant runs", self.constant_runs == other.constant_runs),
            ("memexport", self.memexport == other.memexport),
            (
                "memexport records",
                self.memexport_records == other.memexport_records,
            ),
            ("tessellated", self.tessellated == other.tessellated),
            ("notes", self.notes == other.notes),
            ("flags", self.flags == other.flags),
            ("loop counts", self.loop_counts == other.loop_counts),
        ];
        fields
            .into_iter()
            .find(|&(_, same)| !same)
            .map(|(name, _)| name)
    }
}

/// `Translated::vertex_words` of a slot read at indices the shader computed
pub const WHOLE_BUFFER: u32 = u32::MAX;

/// A slot's fetch index the shader computes, as an expression a draw can bound
/// (`Translated::vertex_computed`)
#[derive(Clone, Debug, PartialEq)]
pub struct ComputedFetch {
    /// The index of every fetch of the slot, each once
    pub indices: Vec<crate::vertex_index_reach::Expr>,
    /// The fetched fields the indices are made from, each once (`Expr::fields`)
    pub fields: Vec<crate::vertex_index_reach::FetchedField>,
    /// Words per element, and words of an element any fetch of the slot reads
    pub stride: u32,
    pub words: u32,
}

/// Debugging: a traced shader's buffer, gl_FragCoord (pixel shaders) and the traced pixel or
/// vertex range (`Builder::declare_trace`)
#[derive(Clone, Copy)]
struct Trace {
    buffer: Id,
    coord: Option<Id>,
    wanted: [u32; 2],
}

/// `ControlConstants::param_gen`: pixel centres at +0.5 (PA_SU_VTX_CNTL PIX_CENTER 1)
pub const PARAM_GEN_OPENGL_CENTER: u32 = 1 << 16;
/// `ControlConstants::param_gen`: a point primitive generates the S/T coordinates in Z/W.
pub const PARAM_GEN_POINT_COORD: u32 = 1 << 17;

/// `ControlConstants::patch` bits. The inputs a patch's vertex shader gets are not documented
/// here: R0.x = the patch index, R0.yzw = the corner's barycentric coordinates and R1.x = the
/// corner number is the working assumption (Fable II's terrain compares R1.x with 0, 1, 3, 2
/// and reads R0.y, R0.z); the other bits select alternatives while the convention is settled
pub const PATCH_ON: u32 = 1;
/// R1.x = 0 instead of the corner number
pub const PATCH_R1_ZERO: u32 = 2;
/// Quad patches, tessellated: each is a grid of (S + 1)² vertices, S its segments a side, and
/// a vertex index is `quad_patch_vertex` (patch, S, j, i): (u, v) = (i, j) / S in R0.y, R0.z;
/// the renderer draws two triangles a grid square
pub const PATCH_QUAD: u32 = 8;
/// With `PATCH_QUAD`: the shader is the tessellation evaluation stage of a hardware
/// tessellated patch (`crate::tessellation`): R0 = (patch number, u, v, 0) from the patch's
/// cell (number << 5 | segments - 1, a per-patch input at location 0) and the tessellation
/// coordinate; no point size, no vertex index (memory exports are not tessellated so)
pub const PATCH_HARDWARE: u32 = 1 << 8;
/// Triangle patches, tessellated: the half of a quad patch's grid with i + j <= S, the same
/// vertex index (`quad_patch_vertex`). R0.xyz = the barycentric coordinates and R1.x = the
/// patch number, as Halo: Reach's terrain shader reads them. It also permutes R0.xyz by a code
/// in R1.y; the coordinates here are given in one order, so the code stays 0, for which that
/// shader takes the first corner's weight from R0.z, the second's from R0.y, the third's from R0.x
pub const PATCH_TRIANGLE: u32 = 1 << 9;
/// Not a patch: a rectangle list whose vertex shader reads no vertex buffer; the shader
/// completes the fourth corner itself (`shader::rectangle`)
pub const PATCH_RECTANGLE: u32 = 1 << 10;
/// Bits of the grid column, row and S - 1 in a quad patch vertex index (S at most 32)
const PATCH_GRID_BITS: u32 = 6;
const PATCH_SEGMENT_BITS: u32 = 5;

/// The vertex index of grid vertex (`i`, `j`) of quad patch `patch` with `segments` a side
pub fn quad_patch_vertex(patch: u32, segments: u32, j: u32, i: u32) -> u32 {
    let at = (patch << PATCH_SEGMENT_BITS | (segments - 1)) << PATCH_GRID_BITS | j;
    at << PATCH_GRID_BITS | i
}
/// Bits 4-6: which permutation of the barycentric axes the corners take (0: corner k = axis k)
pub const PATCH_ORDER_SHIFT: u32 = 4;
const PATCH_ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// Loops are unrolled up to this many iterations. More (the count has 8 bits; Halo: Reach has
/// 150) need a SPIR-V loop, whose body is emitted once
pub(crate) const MAX_UNROLLED_ITERATIONS: u32 = 64;

#[derive(Clone, Copy)]
enum LoopAl {
    Static(i32),
    Dynamic {
        counter: Id,
        start: i32,
        step: i32,
        count: u32,
    },
}

#[derive(Clone, Copy)]
pub(super) enum DestTarget {
    Fixed(u32),
    Relative(RelativeDest),
}

#[derive(Clone, Copy)]
pub(super) struct RelativeDest {
    counter: Id,
    offset: i32,
    step: i32,
    registers: u64,
}

#[derive(Clone, Copy)]
pub(super) enum ScalarOperands {
    Inactive,
    Folded(f32),
    ConstantResult(Id),
    ClearPredicate,
    Channels { x: Id, w: Id },
}

/// Instructions emitted for one shader at most, unrolled copies counted: the limit per loop
/// alone let three nested loops of 32 make 32768 copies of the body (29 ms, 4 MB of SPIR-V)
pub(crate) const MAX_EMITTED_INSTRUCTIONS: u32 = 16384;
/// `skip` once an EXEC_END ran: every clause after is skipped
const SKIP_ALL: i32 = i32::MAX;

/// `volumes` / `cubes` have bit n set when texture fetch constant n is a 3D / cube texture:
/// the fetch instruction does not say, the constant does, so a shader is translated per kind
/// of texture it is drawn with (2D otherwise).
pub fn translate(
    words: &[u32],
    stage: Stage,
    interpolants: u32,
    volumes: u32,
    cubes: u32,
    control: &ControlConstants,
) -> Result<Translated, String> {
    translate_for_device(
        words,
        stage,
        interpolants,
        volumes,
        cubes,
        control,
        DeviceOptions::default(),
    )
}

/// What the device lets a translation use
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeviceOptions {
    /// The sampler LOD bias is applied in the shader, clamped to this (`device`'s
    /// `sampler_lod_bias_in_shader`)
    pub sampler_lod_bias_limit: Option<f32>,
    /// The vertex cache binding contains [cache, upload] and may be indexed per draw.
    pub indexed_vertex_buffers: bool,
}

pub fn translate_for_device(
    words: &[u32],
    stage: Stage,
    interpolants: u32,
    volumes: u32,
    cubes: u32,
    control: &ControlConstants,
    device: DeviceOptions,
) -> Result<Translated, String> {
    translate_decoded(
        &DecodedShader::new(words),
        stage,
        interpolants,
        volumes,
        cubes,
        control,
        device,
        SamplerMode::Instruction,
    )
}

/// The worker uses the same descriptor layout that inspection selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SamplerMode {
    Instruction,
    FetchConstants,
}

impl SamplerMode {
    fn with_fallback<T>(self, mut attempt: impl FnMut(Self) -> (T, bool)) -> T {
        let (result, slots_full) = attempt(self);
        if slots_full && self == Self::Instruction {
            return attempt(Self::FetchConstants).0;
        }
        result
    }

    fn notes(self) -> Vec<&'static str> {
        match self {
            Self::Instruction => Vec::new(),
            Self::FetchConstants => vec![
                "sampler overrides exceed this stage's descriptor slots; using fetch constants",
            ],
        }
    }
}

pub(crate) fn translate_decoded(
    decoded: &DecodedShader,
    stage: Stage,
    interpolants: u32,
    volumes: u32,
    cubes: u32,
    control: &ControlConstants,
    device: DeviceOptions,
    mode: SamplerMode,
) -> Result<Translated, String> {
    decoded.validate(stage, control)?;
    let DecodedShader {
        slots,
        clauses: cfs,
        jumps,
        ..
    } = decoded;
    let mut reciprocal_operands = reciprocals::ReciprocalOperands::of_shader(cfs, slots);
    mode.with_fallback(|sampler_mode| {
        let mut builder = Builder::for_device(stage, interpolants, control, device, sampler_mode);
        builder.volumes = volumes;
        builder.cubes = cubes;
        builder.reciprocal_operands = std::mem::take(&mut reciprocal_operands);
        builder.usage.flags = decoded.flags(stage);
        builder.usage.loops = decoded.loops(stage);
        builder.jumps = *jumps != Jumps::None;
        if builder.jumps {
            builder.jump_targets.push(0);
            builder.jump_targets.extend(
                cfs.iter()
                    .filter(|clause| clause.opcode() == CfOpcode::CondJmp)
                    .map(|clause| clause.jump_address() as i32),
            );
            builder.jump_targets.sort_unstable();
            builder.jump_targets.dedup();
        }
        let emitted = decoded.emit_clauses(&mut builder, 0..cfs.len(), control);
        let full = builder.usage.bindings_full;
        if full {
            // A retry changes the sampler layout, not the ALU data flow.
            reciprocal_operands = std::mem::take(&mut builder.reciprocal_operands);
        }
        (emitted.map(|()| builder.finish()), full)
    })
}

/// Resources and outputs discovered independently by inspection and SPIR-V emission.
/// Only emission has code, computed vertex indices and memory export records.
struct ShaderUsage {
    inputs: vertex::VertexInputs,
    constants: ConstantReads,
    interpolants: u32,
    colors: u32,
    tessellated: bool,
    sampler_mode: SamplerMode,
    bindings: Vec<TextureBinding>,
    bindings_full: bool,
    notes: Vec<&'static str>,
    flags: RuntimeFlags,
    loops: RuntimeLoops,
}

impl ShaderUsage {
    fn new(stage: Stage, patch: u32, sampler_mode: SamplerMode) -> Self {
        Self {
            inputs: Default::default(),
            constants: ConstantReads::default(),
            interpolants: 0,
            colors: 0,
            tessellated: stage == Stage::Vertex
                && patch & PATCH_QUAD != 0
                && patch & PATCH_HARDWARE != 0,
            sampler_mode,
            bindings: Vec::new(),
            bindings_full: false,
            notes: sampler_mode.notes(),
            flags: RuntimeFlags::default(),
            loops: RuntimeLoops::default(),
        }
    }

    fn finish(
        self,
        spirv: Vec<u32>,
        vertex_computed: Vec<Option<ComputedFetch>>,
        memexport_records: u32,
    ) -> Translated {
        let texture_bindings = self.bindings;
        let (textures, texture_mask) = fetch::texture_usage(&texture_bindings);
        Translated {
            spirv,
            vertex_slots: self.inputs.slots,
            vertex_words: self.inputs.words,
            vertex_strides: self.inputs.strides,
            vertex_range_strides: self.inputs.range_strides,
            vertex_computed,
            position_fetch: self.inputs.position_fetch,
            position_format: self.inputs.position_format,
            position_signed: self.inputs.position_signed,
            position_index_computed: self.inputs.position_index_computed,
            textures,
            texture_bindings,
            sampler_mode: self.sampler_mode,
            texture_mask,
            memexport: memexport_records != 0,
            memexport_records,
            tessellated: self.tessellated,
            interpolants: self.interpolants,
            colors: self.colors,
            constants: self.constants.count,
            constants_used: self.constants.used,
            constant_runs: self.constants.runs(),
            notes: self.notes,
            flags: self.flags.words(),
            loop_counts: self.loops.count_masks(),
        }
    }
}

struct Builder {
    m: Module,
    stage: Stage,
    void: Id,
    boolean: Id,
    float: Id,
    vec4: Id,
    bvec4: Id,
    int: Id,
    uint: Id,
    /// Function variables: register file (vec4[n], n the registers it reaches:
    /// `registers_reached`), previous scalar, raw position
    registers: Id,
    /// Registers the register file must hold: the highest register number reached through it
    /// + 1. Adreno keeps a dynamically indexed array (relative destinations in a SPIR-V loop)
    /// in registers only while it fits a thread's 48 vec4s; vec4[64] went to scratch memory
    registers_reached: u32,
    /// The highest register index relative accesses clamp to (`registers_reached` - 1),
    /// defined in `finish`
    register_limit: Id,
    previous: Id,
    /// Index read by the last full VFETCH, before any destination writes.
    vertex_fetch_index: Id,
    /// The LOD TEX_SET_TEX_LOD set, read by fetches with USE_REG_LOD (float, function scope)
    texture_lod: Id,
    /// The gradients TEX_SET_GRADIENTS_H and _V set (horizontal, vertical; xyz of a vec4,
    /// function scope), read by fetches with USE_REG_GRADIENTS
    gradients: [Id; 2],
    /// The predicate register (PRED_SET*, predicated instructions and clauses)
    predicate: Id,
    /// Active loop-index (`aL`) stack for unrolled and structured SPIR-V loops
    loop_al: Vec<LoopAl>,
    /// Instructions emitted so far, unrolled copies included (`MAX_EMITTED_INSTRUCTIONS`)
    emitted_instructions: u32,
    /// The address register a0 (MOVA*, relative constant addressing)
    address: Id,
    /// The control flow clause execution resumes at (`emit_clauses`); used when the shader
    /// has jumps
    skip: Id,
    jumps: bool,
    /// Sorted unique clause indices that `skip` can hold (`0` plus all `CondJmp` targets)
    jump_targets: Vec<i32>,
    /// What translation knows of `skip` where code is being emitted (`SkipKnown`): clauses
    /// no jump can have skipped are emitted without the runtime check and its lane mask
    skip_known: SkipKnown,
    /// Structured selections being emitted (`branch_merging`): a jump inside one is taken
    /// in some lanes only, as under a lane mask
    branch_depth: u32,
    /// Cached SSA values whose definitions dominate only within the current block
    block_values: BlockValues,
    /// Top-level `(size, 1.0 / size)` of the sampled images as float vectors, by image and
    /// component count, queried once in `entry` (`texture_size`)
    texture_sizes: FastMap<(Id, u32), (Id, Id)>,
    /// Where the instructions being emitted take effect (predicates and jumps
    /// as a lane mask, `when_active`), None: everywhere. Branches would leave lanes of a quad
    /// behind, and implicit-LOD samples need all four (Vulkan leaves derivatives undefined
    /// in non-uniform control flow: GoW's armour textures flickered on small triangles)
    active: Option<Id>,
    /// `ControlConstants::patch`
    patch: u32,
    /// The entry point calling the guest shader (`PATCH_RECTANGLE`), else empty
    rectangle_entry: Instructions,
    /// `ControlConstants::param_gen`
    param_gen: u32,
    /// `ControlConstants::capture_position` (vertex shaders)
    capture_position: bool,
    /// Texture fetch constants that are 3D / cube textures (bit per constant)
    volumes: u32,
    cubes: u32,
    raw_position: Id,
    raw_point_size: Id,
    /// The vertex shader writes its point size export (63, oPts)
    writes_point_size: bool,
    /// Debugging (`FREY_PS_SHOW_AT`): the shown register as it was after that instruction
    show_snapshot: Id,
    show_snapshot_taken: bool,
    /// Its export 61 is the pixel's depth (`ControlConstants::depth_export`)
    depth_export: bool,
    depth_output: DepthOutput,
    skip_fixed_alpha_test: bool,
    /// It writes export 61 while that is not the depth: the write goes to the point size's
    /// register, declared for it, and nowhere else
    depth_export_dropped: bool,
    uniforms: UniformBlock,
    vertices: Id,
    /// The vertex cache buffer (`BINDING_VERTEX_CACHE`)
    vertex_cache: Id,
    indexed_vertex_buffers: bool,
    /// Debugging (`FREY_PS_TRACE`, `FREY_VS_TRACE`): what is traced (`declare_trace`)
    trace: Option<Trace>,
    /// eA (a Private vec4; 0 until a memory export is seen)
    memexport_address: Id,
    /// eM writes so far (the next one's record number within its vertex or pixel)
    memexport_records: u32,
    /// The records each vertex or pixel writes, a constant defined at `finish` (0 until needed)
    memexport_per_invocation: Id,
    push: Id,
    stage_interface: StageInterface,
    usage: ShaderUsage,
    /// Entry-loaded images in the same order as the guest bindings.
    sampled_images: Vec<fetch::SampledTexture>,
    sampler_lod_bias_limit: Option<f32>,
    // The restored gain and clamped bias dominate the shader body like uniform loads.
    texture_uniforms: [Option<(Id, Id)>; TEXTURE_CONSTANTS as usize],
    /// R0.x (the vertex index a vertex shader starts with) written: later fetches indexed by
    /// it may reach past the draw's indices
    index_written: bool,
    /// Unique index values per slot. A direct or incompatible fetch rules
    /// the slot out permanently (None), even if later fetches compute an index.
    fetch_indices: [Option<Vec<Id>>; VERTEX_SLOTS],
    /// Values that are a field fetched with the vertex's own index
    /// (`vertex_index_reach::Definitions::fetched`)
    fetched_fields: crate::vertex_index_reach::FetchedFields,
    main: Id,
    /// Code of `main` after its variables (SPIR-V wants these first): (opcode, operands)
    body: Instructions,
    /// Per-channel scalar SSA values of the 64 guest registers (`None`: still `initial_channels`).
    /// Keeping channels scalar avoids `vec4` shuffle/insert/extract churn and dead-lane math.
    regs: [[Option<Id>; 4]; REGISTERS as usize],
    /// Result IDs reserved on first read and defined in the prologue
    initial: [Option<Id>; REGISTERS as usize],
    /// Per-channel scalar values extracted from `initial` once in `entry` when first read
    initial_channels: [[Option<Id>; 4]; REGISTERS as usize],
    /// Active lane-mask condition factors currently nested in `when_active`
    active_factors: Vec<Id>,
    /// Bool constants read so far, as entry block values (`flag_condition`)
    flag_values: Vec<(u32, Id)>,
    /// Instructions after the prologue, before the body: initial register and constant loads
    entry: Instructions,
    emitting_entry: bool,
    /// The function's first block, and the block being emitted (phis name their predecessors)
    entry_label: Id,
    block: Id,
    /// Nesting depth of real SPIR-V `OpLoopMerge` loops (while > 0, registers use the array)
    loop_depth: u32,
    /// Bitmask of registers written inside the current outermost SPIR-V loop
    written_in_loop: u64,
    /// Function-scope `int` loop counter variables declared at the top of `main`
    loop_counters: Vec<Id>,
    /// Per-lane "goes round again" flags of the loops made of jumps back (`emit_jump_loop`),
    /// function variables declared at the top of `main`; with any, the state registers live in
    /// variables, as with `loop_counters`
    jump_loop_lanes: Vec<Id>,
    /// Current SSA IDs outside structured loops, indexed by StateRegister.
    state: [Id; StateRegister::ALL.len()],
    /// Entry-hoisted `(in_cache, base)` per vertex slot
    slot_bases: [Option<(Id, Id)>; VERTEX_SLOTS],
    /// Result IDs requiring a deduplicated `NoContraction` decoration if kept by DCE
    no_contraction: Vec<bool>,
    /// Operands whose multiplies keep the 0 rule (`reciprocals`)
    reciprocal_operands: reciprocals::ReciprocalOperands,
}

impl Builder {
    #[cfg(test)]
    fn new(stage: Stage, interpolants: u32, control: &ControlConstants) -> Self {
        Self::for_device(
            stage,
            interpolants,
            control,
            DeviceOptions::default(),
            SamplerMode::Instruction,
        )
    }

    fn for_device(
        stage: Stage,
        interpolants: u32,
        control: &ControlConstants,
        device: DeviceOptions,
        sampler_mode: SamplerMode,
    ) -> Self {
        let mut m = Module::new();
        let void = m.void();
        let boolean = m.boolean();
        let float = m.float();
        let vec4 = m.vector(float, 4);
        let bvec4 = m.vector(boolean, 4);
        let int = m.int();
        let uint = m.uint();
        let main = m.id();
        let registers = m.id();
        let register_limit = m.id();
        let entry_label = m.id();
        let previous = m.id();
        let vertex_fetch_index = m.id();
        let texture_lod = m.id();
        let gradients = [m.id(), m.id()];
        let predicate = m.id();
        let address = m.id();
        let skip = m.id();
        let raw_position = m.id();
        let raw_point_size = m.id();
        let show_snapshot = m.id();
        let state = StateRegister::initial_values(&mut m, vec4);
        let uniforms = UniformBlock::declare(&mut m, stage, vec4);
        let mut builder = Self {
            m,
            stage,
            void,
            boolean,
            float,
            vec4,
            bvec4,
            int,
            uint,
            registers,
            registers_reached: 0,
            register_limit,
            previous,
            vertex_fetch_index,
            texture_lod,
            gradients,
            address,
            skip,
            jumps: false,
            jump_targets: Vec::new(),
            skip_known: SkipKnown::Exactly(0),
            branch_depth: 0,
            block_values: BlockValues::default(),
            texture_sizes: FastMap::default(),
            active: None,
            patch: control.patch,
            rectangle_entry: Instructions::default(),
            param_gen: control.param_gen,
            capture_position: control.capture_position && stage == Stage::Vertex,
            predicate,
            volumes: 0,
            cubes: 0,
            raw_position,
            raw_point_size,
            writes_point_size: false,
            show_snapshot,
            show_snapshot_taken: false,
            depth_export: control.depth_export,
            depth_output: control.depth_output,
            skip_fixed_alpha_test: control.skip_fixed_alpha_test,
            depth_export_dropped: false,
            uniforms,
            vertices: 0,
            vertex_cache: 0,
            indexed_vertex_buffers: device.indexed_vertex_buffers,
            push: 0,
            stage_interface: StageInterface::default(),
            trace: None,
            usage: ShaderUsage::new(stage, control.patch, sampler_mode),
            sampled_images: Vec::new(),
            sampler_lod_bias_limit: device.sampler_lod_bias_limit,
            texture_uniforms: [None; TEXTURE_CONSTANTS as usize],
            loop_al: Vec::new(),
            emitted_instructions: 0,
            memexport_address: 0,
            memexport_records: 0,
            memexport_per_invocation: 0,
            index_written: false,
            fetch_indices: std::array::from_fn(|_| Some(Vec::new())),
            fetched_fields: Default::default(),
            main,
            body: Instructions::default(),
            regs: [[None; 4]; REGISTERS as usize],
            initial: [None; REGISTERS as usize],
            reciprocal_operands: Default::default(),
            initial_channels: [[None; 4]; REGISTERS as usize],
            active_factors: Vec::new(),
            flag_values: Vec::new(),
            entry: Instructions::default(),
            emitting_entry: false,
            entry_label,
            block: entry_label,
            loop_depth: 0,
            written_in_loop: 0,
            loop_counters: Vec::new(),
            jump_loop_lanes: Vec::new(),
            state,
            slot_bases: [None; VERTEX_SLOTS],
            no_contraction: Vec::new(),
        };
        builder.declare_interface(interpolants, control.clip_unbiased_depth);
        builder
    }

    // Code buffering

    fn code(&mut self, opcode: u16, operands: &[u32]) {
        self.body.push(opcode, operands);
    }

    /// Entry loads dominate the body and cannot refer to values defined there.
    fn in_entry<T>(&mut self, emit: impl FnOnce(&mut Self) -> T) -> T {
        debug_assert!(!self.emitting_entry);
        self.emitting_entry = true;
        std::mem::swap(&mut self.body, &mut self.entry);
        let result = emit(self);
        std::mem::swap(&mut self.body, &mut self.entry);
        self.emitting_entry = false;
        result
    }

    fn compute(&mut self, opcode: u16, result_type: Id, operands: &[u32]) -> Id {
        self.block_values.emit_result(
            &mut self.m,
            &mut self.body,
            !self.emitting_entry,
            opcode,
            result_type,
            operands,
        )
    }

    fn glsl(&mut self, result_type: Id, instruction: u32, operands: &[Id]) -> Id {
        let import = self.m.glsl();
        let mut compute = |words: &[Id]| self.compute(op::EXT_INST, result_type, words);
        match operands {
            &[a] => compute(&[import, instruction, a]),
            &[a, b] => compute(&[import, instruction, a, b]),
            &[a, b, c] => compute(&[import, instruction, a, b, c]),
            _ => compute(&[&[import, instruction][..], operands].concat()),
        }
    }

    fn label(&mut self, id: Id) {
        self.code(op::LABEL, &[id]);
        self.block = id;
        self.block_values.clear();
    }

    /// Runs `body` where `condition` holds, in a structured selection; registers it changed
    /// get phis at the merge
    fn branch_merging(
        &mut self,
        condition: Id,
        body: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        let header = self.block;
        let before = self.regs;
        let before_state = self.state;
        let (then, merge) = (self.m.id(), self.m.id());
        self.code(op::SELECTION_MERGE, &[merge, value::SELECTION_CONTROL_NONE]);
        self.code(op::BRANCH_CONDITIONAL, &[condition, then, merge]);
        self.label(then);
        self.branch_depth += 1;
        let result = body(self);
        self.branch_depth -= 1;
        result?;
        let then_end = self.block;
        self.code(op::BRANCH, &[merge]);
        self.label(merge);
        let float = self.float;
        for index in 0..REGISTERS as usize {
            for channel in 0..4 {
                let (old, new) = (before[index][channel], self.regs[index][channel]);
                if old == new
                    || (old.is_none()
                        && new.is_some()
                        && new == self.initial_channels[index][channel])
                {
                    continue;
                }
                let Some(new) = new else { continue };
                let old = match old {
                    Some(old) => old,
                    None => self.initial_channel(index as u32, channel as u32),
                };
                if old == new {
                    self.regs[index][channel] = Some(old);
                    continue;
                }
                let phi = self.compute(op::PHI, float, &[new, then_end, old, header]);
                self.regs[index][channel] = Some(phi);
            }
        }
        if self.loop_depth == 0 {
            self.merge_state(before_state, then_end, header);
        }
        Ok(())
    }

    // Values

    fn fconst(&mut self, value: f32) -> Id {
        self.m.float_constant(value)
    }

    fn vconst(&mut self, values: [f32; 4]) -> Id {
        let ids = values.map(|v| self.fconst(v));
        let vec4 = self.vec4;
        self.m.constant_composite(vec4, &ids)
    }

    fn splat(&mut self, scalar: Id) -> Id {
        let vec4 = self.vec4;
        self.compute(
            op::COMPOSITE_CONSTRUCT,
            vec4,
            &[scalar, scalar, scalar, scalar],
        )
    }

    fn vector_from_channels(&mut self, channels: [Id; 4]) -> Id {
        let vector = self.compute(op::COMPOSITE_CONSTRUCT, self.vec4, &channels);
        self.block_values
            .components
            .insert(vector, channels.map(Some));
        vector
    }

    /// The channel table already deduplicates these extracts within the block.
    fn component(&mut self, vector: Id, index: u32) -> Id {
        let channels = self.block_values.components.entry(vector).or_default();
        *channels[index as usize].get_or_insert_with(|| {
            let id = self.m.id();
            self.body
                .result(op::COMPOSITE_EXTRACT, self.float, id, &[vector, index]);
            id
        })
    }

    /// The shader multiply: 0 times anything (infinity, NaN) is 0. AMD's R600 ISA (the next
    /// family) documents MUL, MULADD and DOT4 so ("0*anything = 0") and adds *_IEEE variants
    /// for the IEEE rule; Xenos has no IEEE variants of its multiplies, so its MUL, MULADD and
    /// dot products are taken as the 0-rule ones. The IEEE product turned a black loading
    /// frame's log(0) = -inf into NaN in Forza Horizon 2's exposure, which the next frames
    /// carried on: the level stayed black. `vector`: vec4 operands, else floats.
    /// Finite multiply: `OpFMul` directly because Inf/NaN-producing scalar ops (`LOG2`, `EXP2`,
    /// `RECIP`, `RECIPSQ`, `SQRT`) are `NClamp`-bounded to IEEE `±f32::MAX` (AMD R600 `*_CLAMP`
    /// convention) at their source, so `0 * x` stays `0` without expanding every multiply into
    /// a 6-op `min(|a|, |b|) == 0` sequence. Sums and products still overflow to infinity; the
    /// zero such a value meets is its own reciprocal (`reciprocals`).
    fn legacy_mul(&mut self, a: Id, b: Id, vector: bool) -> Id {
        let kind = if vector { self.vec4 } else { self.float };
        self.compute(op::F_MUL, kind, &[a, b])
    }

    fn legacy_dot(&mut self, a: Id, b: Id, count: u32) -> Id {
        let float = self.float;
        if count == 4 {
            if self.stage == Stage::Vertex {
                // Xenos DOT4 accumulates all four products with extended internal precision
                // before rounding once to f32. Lowering OpDot to left-to-right f32 FMAs loses
                // low bits when large world coordinates cancel (e.g. reversed-Z clip.z and
                // clip.w differing only by near = 0.01), inverting depth order on thin offsets.
                return self.compensated_dot4(a, b);
            }
            return self.compute(op::DOT, float, &[a, b]);
        }
        let products = self.legacy_mul(a, b, true);
        let mut sum = self.component(products, 0);
        for index in 1..count {
            let part = self.component(products, index);
            sum = self.compute(op::F_ADD, float, &[sum, part]);
        }
        sum
    }

    fn legacy_dot_vec3(&mut self, a: Id, b: Id) -> Id {
        let float = self.float;
        self.compute(op::DOT, float, &[a, b])
    }

    /// Per component: 1.0 where `condition` holds, else 0.0.
    fn select_one(&mut self, condition: Id, vector: bool) -> Id {
        if vector {
            let (one, zero) = (self.vconst([1.0; 4]), self.vconst([0.0; 4]));
            let vec4 = self.vec4;
            self.compute(op::SELECT, vec4, &[condition, one, zero])
        } else {
            let (one, zero) = (self.fconst(1.0), self.fconst(0.0));
            let float = self.float;
            self.compute(op::SELECT, float, &[condition, one, zero])
        }
    }

    fn compare(&mut self, opcode: u16, a: Id, b: Id, vector: bool) -> Id {
        let result = if vector { self.bvec4 } else { self.boolean };
        self.compute(opcode, result, &[a, b])
    }

    /// Stores `value` (of type `ty`) to `pointer` where the lanes are active (`active`): the
    /// old value elsewhere, without a branch
    fn store(&mut self, pointer: Id, ty: Id, value: Id) {
        let value = match self.active {
            Some(active) => {
                let old = self.compute(op::LOAD, ty, &[pointer]);
                self.select(ty, active, value, old)
            }
            None => value,
        };
        self.code(op::STORE, &[pointer, value]);
    }

    /// `condition ? a : b` for a scalar or a vec4 of type `ty` (SPIR-V 1.3: a vector select
    /// takes a vector of booleans)
    fn select(&mut self, ty: Id, condition: Id, a: Id, b: Id) -> Id {
        if a == b {
            return a;
        }
        let condition = if ty == self.vec4 {
            if self.active == Some(condition) {
                match self.block_values.active_bvec4 {
                    Some(v) => v,
                    None => {
                        let bvec4 = self.bvec4;
                        let v = self.compute(op::COMPOSITE_CONSTRUCT, bvec4, &[condition; 4]);
                        self.block_values.active_bvec4 = Some(v);
                        v
                    }
                }
            } else {
                let bvec4 = self.bvec4;
                self.compute(op::COMPOSITE_CONSTRUCT, bvec4, &[condition; 4])
            }
        } else {
            condition
        };
        self.compute(op::SELECT, ty, &[condition, a, b])
    }

    /// Runs `body` with the lanes where `condition` holds (and that were active) active: no
    /// branch, its stores keep the old values elsewhere (`store`)
    fn when_active(
        &mut self,
        condition: Id,
        body: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        if self.active_factors.contains(&condition) {
            return body(self);
        }
        let boolean = self.boolean;
        let outer = self.active;
        let outer_bvec4 = self.block_values.active_bvec4;
        let active = match outer {
            Some(outer) => self.compute(op::LOGICAL_AND, boolean, &[outer, condition]),
            None => condition,
        };
        self.active = Some(active);
        self.block_values.active_bvec4 = None;
        self.active_factors.push(condition);
        let result = body(self);
        self.active_factors.pop();
        self.active = outer;
        self.block_values.active_bvec4 = outer_bvec4;
        result
    }

    /// Discards the pixel when `condition` (bool) holds.
    fn kill_if(&mut self, condition: Id) {
        let condition = match self.active {
            Some(active) => {
                let boolean = self.boolean;
                self.compute(op::LOGICAL_AND, boolean, &[active, condition])
            }
            None => condition,
        };
        let (kill, merge) = (self.m.id(), self.m.id());
        self.code(op::SELECTION_MERGE, &[merge, value::SELECTION_CONTROL_NONE]);
        self.code(op::BRANCH_CONDITIONAL, &[condition, kill, merge]);
        self.label(kill);
        self.code(op::KILL, &[]);
        self.label(merge);
    }

    pub(super) fn is_jump_target(&self, index: usize) -> bool {
        self.jumps && self.jump_targets.binary_search(&(index as i32)).is_ok()
    }

    fn skip_condition(&mut self, index: usize) -> Id {
        let clause = index as i32;
        let boolean = self.boolean;
        let skip = self.load_state(StateRegister::Skip);
        // `skip` only ever holds `0`, a `CondJmp` target, or `SKIP_ALL`, so `skip <= clause`
        // is identical to `skip <= max_target_le_clause`, letting consecutive clauses between
        // jump targets share one comparison and one `bvec4` lane mask via CSE.
        let canonical = self
            .jump_targets
            .iter()
            .copied()
            .take_while(|&t| t <= clause)
            .last()
            .unwrap_or(0);
        let here = self.m.int_constant(canonical);
        self.compute(op::S_LESS_THAN_EQUAL, boolean, &[skip, here])
    }

    /// Runs `body` where clause `index` is not skipped by a jump (always when there are none).
    /// `samples`: the body takes texture samples (`Builder::guarded`)
    fn unless_skipped(
        &mut self,
        index: usize,
        reach: Reach,
        samples: bool,
        body: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        match reach {
            Reach::All => body(self),
            Reach::None => Ok(()),
            Reach::Partial => {
                let condition = self.skip_condition(index);
                self.guarded(condition, samples, body)
            }
        }
    }

    /// Runs `body` where `condition` holds. A pixel shader's texture samples need every lane of
    /// their quad for the implicit LOD (Vulkan leaves derivatives undefined in non-uniform
    /// control flow: GoW's armour flickered), so a body with samples keeps all lanes running
    /// under the lane mask (`when_active`). Any other body is a branch: the lane mask's
    /// select per written channel cost Qualcomm's compiler twice the build time of FC3's
    /// heaviest pixel shaders, a branch about 30 % less than the mask (phone A/B 2026-12-14).
    /// Vertex shaders keep the lane mask (not measured). FREY_PREDICATE_BRANCHES=1: always
    /// a branch.
    fn guarded(
        &mut self,
        condition: Id,
        samples: bool,
        body: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        let branch = predicate_branches() || (self.stage == Stage::Pixel && !samples);
        if branch {
            self.branch_merging(condition, body)
        } else {
            self.when_active(condition, body)
        }
    }

    fn set_skip(&mut self, clause: i32) {
        let all_lanes = self.active.is_none() && self.branch_depth == 0;
        self.skip_known.store(clause, all_lanes);
        let value = self.m.int_constant(clause);
        self.store_state(StateRegister::Skip, value);
    }

    fn predicate_condition(&mut self, wanted: bool) -> Id {
        let predicate = self.load_state(StateRegister::Predicate);
        if wanted {
            predicate
        } else {
            self.compute(op::LOGICAL_NOT, self.boolean, &[predicate])
        }
    }

    /// Runs `body` where the predicate equals `wanted`; `samples`: as in `guarded`
    fn when_predicate(
        &mut self,
        wanted: bool,
        samples: bool,
        body: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        let condition = self.predicate_condition(wanted);
        self.guarded(condition, samples, body)
    }

    fn current_loop_al(&self) -> LoopAl {
        self.loop_al.last().copied().unwrap_or(LoopAl::Static(0))
    }

    // Assembly

    /// Emit the epilogue first so debug exports contribute to the register
    /// reads used to prune the prologue. Return sections in execution order.
    fn function_sections(&mut self) -> [Instructions; 4] {
        let zero = self.m.float_constant(0.0);
        let one = self.m.float_constant(1.0);
        let body = std::mem::take(&mut self.body);
        self.block_values.clear();
        self.epilogue(zero);
        self.body.push(op::RETURN, &[]);
        self.body.push(op::FUNCTION_END, &[]);
        let epilogue = std::mem::take(&mut self.body);
        // The epilogue's position capture is the last possible eM write.
        if self.memexport_per_invocation != 0 {
            self.m
                .define_uint_constant(self.memexport_per_invocation, self.memexport_records);
        }
        self.block_values.clear();
        self.prologue(zero, one);
        let prologue = std::mem::take(&mut self.body);
        [prologue, std::mem::take(&mut self.entry), body, epilogue]
    }

    /// SPIR-V function variables must precede the first executable instruction.
    fn declare_locals(&mut self, vec4_ptr: Id, float_ptr: Id, bool_ptr: Id) {
        let has_loops = self.has_loops();
        let m = &mut self.m;
        let int_ptr = m.pointer(value::STORAGE_FUNCTION, self.int);
        if self.registers_reached != 0 {
            let held = self.registers_reached.min(REGISTERS);
            let array = m.array(self.vec4, held);
            let pointer = m.pointer(value::STORAGE_FUNCTION, array);
            m.define_int_constant(self.register_limit, held as i32 - 1);
            m.code(
                op::VARIABLE,
                &[pointer, self.registers, value::STORAGE_FUNCTION],
            );
        }

        let mut local = |ty, id| m.code(op::VARIABLE, &[ty, id, value::STORAGE_FUNCTION]);
        if has_loops {
            local(float_ptr, self.previous);
            local(float_ptr, self.vertex_fetch_index);
            local(float_ptr, self.texture_lod);
            for gradient in self.gradients {
                local(vec4_ptr, gradient);
            }
            local(bool_ptr, self.predicate);
            local(int_ptr, self.address);
            local(int_ptr, self.skip);
        }
        if self.stage == Stage::Vertex {
            local(vec4_ptr, self.raw_position);
        }
        if self.writes_point_size
            || self.stage_interface.frag_depth.is_some()
            || self.depth_export_dropped
        {
            local(vec4_ptr, self.raw_point_size);
        }
        if self.show_snapshot_taken {
            local(vec4_ptr, self.show_snapshot);
        }
        for &counter in &self.loop_counters {
            local(int_ptr, counter);
        }
        for &lane in &self.jump_loop_lanes {
            local(bool_ptr, lane);
        }
    }

    fn prepare_function(&mut self) -> [Instructions; 4] {
        let function_type = self.m.function_type(self.void);
        let vec4_ptr = self.m.pointer(value::STORAGE_FUNCTION, self.vec4);
        let float_ptr = self.m.pointer(value::STORAGE_FUNCTION, self.float);
        let bool_ptr = self.m.pointer(value::STORAGE_FUNCTION, self.boolean);
        if self.stage == Stage::Pixel && self.param_gen != 0 {
            self.declare_param_gen_inputs();
        }
        let function = self.function_sections();
        // The epilogue may add FragCoord and FragDepth to the interface.
        self.declare_entry_point();
        // With an entry point of its own around it, the guest shader is a plain function.
        let guest = if self.completes_rectangles() {
            let guest = self.m.id();
            self.rectangle_entry = self.rectangle_entry(guest, function_type);
            guest
        } else {
            self.main
        };
        self.m.code(
            op::FUNCTION,
            &[
                self.void,
                guest,
                value::FUNCTION_CONTROL_NONE,
                function_type,
            ],
        );
        self.m.code(op::LABEL, &[self.entry_label]);
        self.declare_locals(vec4_ptr, float_ptr, bool_ptr);
        function
    }

    fn finish(mut self) -> Translated {
        let sections = self.prepare_function();
        let function = Function::new(&sections, self.m.id_bound());
        let vertex_computed = self.computed_indices(&function);
        let m = &mut self.m;
        let mut body = function.remove_unused(|id| {
            if self
                .no_contraction
                .get_mut(id as usize)
                .is_some_and(std::mem::take)
            {
                m.decorate(id, value::DECORATION_NO_CONTRACTION, &[]);
            }
        });
        self.rectangle_entry.collect_runs(&mut body, |_| true);
        let spirv = self.m.finish_with_body(&body);
        self.usage
            .finish(spirv, vertex_computed, self.memexport_records)
    }

    /// Debugging (env FREY_PS_SHOW=r<n> or c<n>, FREY_PS_SHOW_SCALE, default 1/16,
    /// FREY_PS_SHOW_HASH=<hash prefix>): that pixel shader writes that register or constant, scaled, as color 0 (alpha 1), to see
    /// which term of a shader's result is off.
    /// Debugging (`FREY_PS_SHOW_AT=<instruction address>`): keeps the shown register or
    /// constant as it is after that instruction (where it runs), for `show_register`
    fn show_snapshot_after(&mut self, address: u32) {
        let at = ps_show_at();
        if self.stage != Stage::Pixel || at != Some(address) || !SHOW_THIS.with(|show| show.get()) {
            return;
        }
        let Some(value) = self.shown_value() else {
            return;
        };
        self.code(op::STORE, &[self.show_snapshot, value]);
        self.show_snapshot_taken = true;
    }

    /// Debugging (`FREY_PS_TRACE`): the trace buffer and gl_FragCoord, in the shader FREY_PS_SHOW_HASH
    /// names
    /// Pixel shaders (`input_vec4` the input vec4 pointer type): FREY_PS_TRACE=<x>,<y> traces
    /// that pixel; vertex shaders: FREY_VS_TRACE=<first vertex>,<count> those vertices. Only the
    /// shader FREY_PS_SHOW_HASH names
    fn declare_trace(&mut self, input_vec4: Id) {
        static PS_TRACE: std::sync::OnceLock<Option<[u32; 2]>> = std::sync::OnceLock::new();
        static VS_TRACE: std::sync::OnceLock<Option<[u32; 2]>> = std::sync::OnceLock::new();
        let parse_pair = |name: &str| {
            let text = std::env::var(name).ok()?;
            let (a, b) = text.split_once(',')?;
            Some([a.trim().parse::<u32>().ok()?, b.trim().parse::<u32>().ok()?])
        };
        let wanted = match self.stage {
            Stage::Pixel => *PS_TRACE.get_or_init(|| parse_pair("FREY_PS_TRACE")),
            Stage::Vertex => *VS_TRACE.get_or_init(|| parse_pair("FREY_VS_TRACE")),
        };
        let Some(wanted) = wanted.filter(|_| SHOW_THIS.with(|show| show.get())) else {
            return;
        };
        let runtime = self.m.runtime_array(self.uint);
        self.m
            .decorate(runtime, value::DECORATION_ARRAY_STRIDE, &[4]);
        let block = self.m.structure(&[runtime]);
        self.m.decorate(block, value::DECORATION_BUFFER_BLOCK, &[]);
        self.m
            .member_decorate(block, 0, value::DECORATION_OFFSET, &[0]);
        let pointer = self.m.pointer(value::STORAGE_UNIFORM, block);
        let buffer = self.m.global(pointer, value::STORAGE_UNIFORM);
        self.m
            .decorate(buffer, value::DECORATION_DESCRIPTOR_SET, &[0]);
        self.m
            .decorate(buffer, value::DECORATION_BINDING, &[BINDING_TRACE]);
        let coord = (self.stage == Stage::Pixel).then(|| {
            let coord = self.m.global(input_vec4, value::STORAGE_INPUT);
            self.m.decorate(
                coord,
                value::DECORATION_BUILT_IN,
                &[value::BUILT_IN_FRAG_COORD],
            );
            self.stage_interface.record_variable(coord);
            coord
        });
        self.trace = Some(Trace {
            buffer,
            coord,
            wanted,
        });
    }

    /// Whether this invocation is traced (`declare_trace`), and its invocation word
    fn traced_here(&mut self, trace: Trace) -> (Id, Id) {
        let (uint, int, boolean, vec4) = (self.uint, self.int, self.boolean, self.vec4);
        let [a, b] = trace.wanted;
        match trace.coord {
            Some(coord) => {
                let position = self.compute(op::LOAD, vec4, &[coord]);
                let (px, py) = (self.component(position, 0), self.component(position, 1));
                let (wx, wy) = (self.fconst(a as f32 + 0.5), self.fconst(b as f32 + 0.5));
                let at_x = self.compute(op::F_ORD_EQUAL, boolean, &[px, wx]);
                let at_y = self.compute(op::F_ORD_EQUAL, boolean, &[py, wy]);
                (
                    self.compute(op::LOGICAL_AND, boolean, &[at_x, at_y]),
                    self.m.uint_constant(0),
                )
            }
            None => {
                let vertex = self.compute(op::LOAD, int, &[self.stage_interface.vertex_index]);
                let (first, end) = (
                    self.m.int_constant(a as i32),
                    self.m.int_constant(a.saturating_add(b) as i32),
                );
                let above = self.compute(op::S_GREATER_THAN_EQUAL, boolean, &[vertex, first]);
                let below = self.compute(op::S_LESS_THAN, boolean, &[vertex, end]);
                let inside = self.compute(op::LOGICAL_AND, boolean, &[above, below]);
                (inside, self.compute(op::BITCAST, uint, &[vertex]))
            }
        }
    }

    /// Debugging (`FREY_PS_TRACE`): at the traced pixel, records the registers the instruction in
    /// `slot` (a fetch or an ALU instruction at `address`) wrote
    fn trace_after(&mut self, address: u32, slot: Slot, fetch: bool) {
        let Some(trace) = self.trace else { return };
        // (header register, value variable or register)
        let mut written: Vec<(u32, Option<Id>, u32)> = Vec::new();
        // FREY_VS_TRACE_EXPORTS: only the exports (position, interpolants) of each vertex
        static VS_TRACE_EXPORTS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let exports_only = self.stage == Stage::Vertex
            && *VS_TRACE_EXPORTS
                .get_or_init(|| std::env::var_os("FREY_VS_TRACE_EXPORTS").is_some());
        if exports_only && (fetch || !Alu(slot).export()) {
            return;
        }
        if fetch {
            written.push((
                Fetch(slot).dest_register(),
                None,
                Fetch(slot).dest_register(),
            ));
        } else {
            let alu = Alu(slot);
            if alu.export() {
                // Vertex exports: the position (62) and interpolants as written
                let dest = alu.vector_dest();
                let variable = match dest {
                    62 => Some(self.raw_position),
                    n if (n as usize) < self.stage_interface.outputs.len()
                        && self.stage == Stage::Vertex =>
                    {
                        self.stage_interface.outputs[n as usize]
                    }
                    _ => None,
                };
                if let Some(variable) = variable {
                    written.push((TRACE_EXPORT + dest, Some(variable), 0));
                }
            } else {
                if alu.vector_write_mask() != 0 {
                    written.push((alu.vector_dest(), None, alu.vector_dest()));
                }
                if alu.scalar_write_mask() != 0 && alu.scalar_dest() != alu.vector_dest()
                    || (alu.scalar_write_mask() != 0 && alu.vector_write_mask() == 0)
                {
                    written.push((alu.scalar_dest(), None, alu.scalar_dest()));
                }
            }
        }
        if written.is_empty() {
            return;
        }
        let (uint, vec4) = (self.uint, self.vec4);
        let (here, invocation) = self.traced_here(trace);
        let (then, merge) = (self.m.id(), self.m.id());
        self.code(op::SELECTION_MERGE, &[merge, value::SELECTION_CONTROL_NONE]);
        self.code(op::BRANCH_CONDITIONAL, &[here, then, merge]);
        self.label(then);
        let element = self.m.pointer(value::STORAGE_UNIFORM, uint);
        let zero = self.m.int_constant(0);
        let words = self
            .m
            .uint_constant(TRACE_RECORD_WORDS * written.len() as u32);
        let count = self.compute(op::ACCESS_CHAIN, element, &[trace.buffer, zero, zero]);
        let (device_scope, relaxed) = (self.m.uint_constant(1), self.m.uint_constant(0));
        let first = self.compute(
            op::ATOMIC_I_ADD,
            uint,
            &[count, device_scope, relaxed, words],
        );
        let uvec4 = self.m.vector(uint, 4);
        for (index, &(header, variable, register)) in written.iter().enumerate() {
            let value = match variable {
                Some(variable) => self.compute(op::LOAD, vec4, &[variable]),
                None => self.load_register(register),
            };
            let bits = self.compute(op::BITCAST, uvec4, &[value]);
            let header = self.m.uint_constant(address << 8 | header);
            let record: Vec<Id> = [header, invocation]
                .into_iter()
                .chain((0..4).map(|k| self.compute(op::COMPOSITE_EXTRACT, uint, &[bits, k])))
                .collect();
            for (k, word) in record.into_iter().enumerate() {
                // Word 0 is the count: records from 1, within the buffer
                let offset = self
                    .m
                    .uint_constant(1 + index as u32 * TRACE_RECORD_WORDS + k as u32);
                let at = self.compute(op::I_ADD, uint, &[first, offset]);
                let limit = self.m.uint_constant(TRACE_WORDS - 1);
                let at = self.glsl(uint, glsl::U_MIN, &[at, limit]);
                let pointer = self.compute(op::ACCESS_CHAIN, element, &[trace.buffer, zero, at]);
                self.code(op::STORE, &[pointer, word]);
            }
        }
        self.code(op::BRANCH, &[merge]);
        self.label(merge);
    }

    /// The register (r<n>), constant (c<n>) or interpolant (i<n>) FREY_PS_SHOW names, now
    fn shown_value(&mut self) -> Option<Id> {
        static PS_SHOW: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let what = PS_SHOW
            .get_or_init(|| std::env::var("FREY_PS_SHOW").ok())
            .as_deref()?;
        let name = what.split_once('.').map_or(what, |(name, _)| name);
        let index = name.get(1..)?.parse::<u32>().ok()?;
        Some(if what.starts_with('c') {
            if index >= STAGE_CONSTANTS {
                return None;
            }
            self.load_constant(index)
        } else if what.starts_with('i') {
            let variable = self
                .stage_interface
                .inputs
                .iter()
                .find(|input| input.location == index)?
                .variable;
            let vec4 = self.vec4;
            self.compute(op::LOAD, vec4, &[variable])
        } else {
            self.load_register(index)
        })
    }

    fn show_register(&mut self) {
        static PS_SHOW: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let Some(what) = PS_SHOW
            .get_or_init(|| std::env::var("FREY_PS_SHOW").ok())
            .as_deref()
        else {
            return;
        };
        if !SHOW_THIS.with(|show| show.get()) {
            return;
        }
        if self.usage.colors & 1 == 0 {
            return;
        }
        // r<n>.<x|y|z|w> shows one component in all three channels
        let (name, component) = match what.split_once('.') {
            Some((name, c)) => (name, "xyzw".find(c).map(|i| i as u32)),
            None => (what, None),
        };
        let _ = name;
        static PS_SHOW_SCALE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let scale: f32 = *PS_SHOW_SCALE.get_or_init(|| {
            std::env::var("FREY_PS_SHOW_SCALE")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(1.0 / 16.0)
        });
        // As it was after FREY_PS_SHOW_AT's instruction, or at the end
        let value = if self.show_snapshot_taken {
            let vec4 = self.vec4;
            self.compute(op::LOAD, vec4, &[self.show_snapshot])
        } else {
            let Some(value) = self.shown_value() else {
                return;
            };
            value
        };
        let (vec4, float, uint) = (self.vec4, self.float, self.uint);
        let one = self.fconst(1.0);
        // FREY_PS_SHOW_BITS=1: one component's 32 bits, a byte a channel from the top (exact
        // where the 8-bit target rounds values): bits = round(r·255) << 24 | g … | a
        static PS_SHOW_BITS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *PS_SHOW_BITS.get_or_init(|| std::env::var("FREY_PS_SHOW_BITS").is_ok_and(|v| v == "1"))
        {
            let single = self.component(value, component.unwrap_or(0));
            let bits = self.compute(op::BITCAST, uint, &[single]);
            let mask = self.m.uint_constant(0xFF);
            let to_255 = self.fconst(1.0 / 255.0);
            let bytes: Vec<Id> = [24u32, 16, 8, 0]
                .iter()
                .map(|&shift| {
                    let shift = self.m.uint_constant(shift);
                    let shifted = self.compute(op::SHIFT_RIGHT_LOGICAL, uint, &[bits, shift]);
                    let byte = self.compute(op::BITWISE_AND, uint, &[shifted, mask]);
                    let byte = self.compute(op::CONVERT_U_TO_F, float, &[byte]);
                    self.compute(op::F_MUL, float, &[byte, to_255])
                })
                .collect();
            let color = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &bytes);
            if let Some(output0) = self.stage_interface.outputs[0] {
                self.code(op::STORE, &[output0, color]);
            }
            return;
        }
        let factor = self.fconst(scale);
        let value = match component {
            Some(c) => {
                let one = self.component(value, c);
                self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[one, one, one, one])
            }
            None => value,
        };
        let scaled = self.compute(op::VECTOR_TIMES_SCALAR, vec4, &[value, factor]);
        let (x, y, z) = (
            self.component(scaled, 0),
            self.component(scaled, 1),
            self.component(scaled, 2),
        );
        let color = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[x, y, z, one]);
        if let Some(output0) = self.stage_interface.outputs[0] {
            self.code(op::STORE, &[output0, color]);
        }
    }

    /// Debugging (`VS_CAPTURE_MARKER`): the raw and clip position as memory-export records
    fn capture_position(&mut self, raw: Id, position: Id) {
        let (int, float, vec4) = (self.int, self.float, self.vec4);
        let marker = self.m.uint_constant(VS_CAPTURE_MARKER);
        let marker = self.compute(op::BITCAST, float, &[marker]);
        let vertex = self.compute(op::LOAD, int, &[self.stage_interface.vertex_index]);
        let vertex = self.compute(op::CONVERT_S_TO_F, float, &[vertex]);
        let zero = self.fconst(0.0);
        let ea = self.compute(op::COMPOSITE_CONSTRUCT, vec4, &[marker, vertex, zero, zero]);
        let exported = self
            .memory_export(EXPORT_ADDRESS, 0xF, ea)
            .and_then(|()| self.memory_export(EXPORT_DATA_FIRST, 0xF, raw))
            .and_then(|()| self.memory_export(EXPORT_DATA_FIRST + 1, 0xF, position))
            .and_then(|()| {
                // eM2: the predicate, eM3: R9 (FREY_VS_CAPTURE_REGISTER=<n>)
                let predicate = self.load_state(StateRegister::Predicate);
                let one = self.fconst(1.0);
                let predicate = self.compute(op::SELECT, float, &[predicate, one, zero]);
                let flags = self.compute(
                    op::COMPOSITE_CONSTRUCT,
                    vec4,
                    &[predicate, zero, zero, zero],
                );
                self.memory_export(EXPORT_DATA_FIRST + 2, 0xF, flags)?;
                static VS_CAPTURE_REGISTER: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
                let n = *VS_CAPTURE_REGISTER.get_or_init(|| {
                    std::env::var("FREY_VS_CAPTURE_REGISTER")
                        .ok()
                        .and_then(|t| t.parse().ok())
                        .unwrap_or(9)
                });
                let register = self.load_register(n);
                self.memory_export(EXPORT_DATA_FIRST + 3, 0xF, register)
            });
        if let Err(reason) = exported {
            eprintln!("FREY_VS_CAPTURE: {reason}");
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// NFS's position + color vertex shader and pass-through pixel shader (FREY_DUMP_SHADERS)
    pub(super) const VERTEX: [u32; 24] = [
        0x30052003, 0x00001200, 0xc4000000, 0x00001005, 0x00001200, 0xc2000000, 0x00001006,
        0x10071200, 0x22000000, 0x30081000, 0x00393a88, 0x00000007, 0x00080000, 0x40263688,
        0x00000300, 0xc80f8000, 0x00000000, 0xc2000000, 0xc80f803e, 0x00000000, 0xc2010100,
        0xc8000000, 0x00000000, 0x02000000,
    ];

    #[test]
    fn known_and_extracted_channels_are_local_to_a_block() {
        let mut b = Builder::new(Stage::Pixel, 0, &ControlConstants::default());
        let channels = [0.0, 1.0, 2.0, 3.0].map(|v| b.fconst(v));
        let vector = b.vector_from_channels(channels);
        assert_eq!(b.component(vector, 2), channels[2]);

        let next = b.m.id();
        b.label(next);
        let extracted = b.component(vector, 2);
        assert_ne!(extracted, channels[2]);
        assert_eq!(b.component(vector, 2), extracted);
        assert_ne!(b.component(vector, 3), extracted);
    }

    #[test]
    fn entry_values_never_reuse_later_body_definitions() {
        let mut b = Builder::new(Stage::Pixel, 0, &ControlConstants::default());
        let zero = b.fconst(0.0);
        let add = |b: &mut Builder| b.compute(op::F_ADD, b.float, &[zero, zero]);
        let body = add(&mut b);
        assert_eq!(add(&mut b), body);
        let entry = b.in_entry(add);
        assert_ne!(entry, body);
        assert_eq!(add(&mut b), body);
        assert_eq!(b.entry.iter().last().unwrap().1[1], entry);
    }

    #[test]
    fn scalar_vertex_index_does_not_require_a_vector_load() {
        let mut b = Builder::new(Stage::Vertex, 0, &ControlConstants::default());
        let index = b.initial_channel(0, 0);
        let zero = b.fconst(0.0);
        for lane in 1..4 {
            assert_eq!(b.initial_channel(0, lane), zero);
        }
        assert_eq!(b.initial[0], None);
        let vector = b.initial_register(0);
        let one = b.fconst(1.0);
        b.prologue(zero, one);
        assert!(b
            .body
            .iter()
            .any(|(op, args)| op == op::CONVERT_S_TO_F && args[1] == index));
        assert!(b.body.iter().any(|(op, args)| {
            op == op::COMPOSITE_CONSTRUCT && args == [b.vec4, vector, index, zero, zero, zero]
        }));
    }

    #[test]
    fn vertex_library_reuse_preserves_guest_streams_and_distinguishes_offsets() {
        // Two float4 attributes in one stream, each consumed by an export.
        let mut packed = VERTEX;
        packed[9] &= !(7 << 27);
        packed[10] = (format::K_32_32_32_32_FLOAT << 16) | 0x688;
        packed[11] = 8;
        packed[13] = packed[10];
        packed[14] = (4 << 8) | 8;
        let compile = |words: &[u32]| {
            translate(words, Stage::Vertex, 0, 0, 0, &ControlConstants::default()).unwrap()
        };
        let reference = compile(&packed);
        let mut bound = packed;
        bound[9] |= (7 << 27) | (1 << 20); // prefetch hint, different guest stream
        bound[10] |= 3 << 12; // signed/integer flags do not change float decoding
        bound[13] |= (1 << 30) | (3 << 12); // mini fetch inherits stream and stride
        let actual = compile(&bound);
        assert_eq!(reference.spirv, actual.spirv);
        assert_eq!(reference.vertex_slots, [0]);
        assert_eq!(actual.vertex_slots, [3]);
        bound[14] += 1 << 8;
        assert_ne!(reference.spirv, compile(&bound).spirv);
    }

    pub(crate) fn validate(words: &[u32]) {
        let directory = std::env::temp_dir().join(format!("frey-spirv-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        // One file per call: tests validating at once wrote the same file over each other
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let number = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = directory.join(format!("shader-{number}.spv"));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap();
        let Ok(output) = std::process::Command::new("spirv-val").arg(&path).output() else {
            return;
        };
        assert!(
            output.status.success(),
            "spirv-val: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    /// Fable II's downsampling pass (ps d13768d5): no interpolants, R0 from PARAM_GEN, its
    /// |R0.yx| × 4 the unnormalized coordinates of four samples
    pub(super) const FABLE_DOWNSAMPLE: [u32; 36] = [
        0x01545002, 0x00001200, 0xc4000000, 0x00004007, 0x00002200, 0x00000000, 0xc8030002,
        0x006db100, 0xa180ff00, 0x46080041, 0x1f1f5688, 0x00a54000, 0x46081041, 0x1f1f5688,
        0x00254000, 0x46083041, 0x1f1f5688, 0x00214000, 0x46082041, 0x1f1f5688, 0x00a14000,
        0xc80f0002, 0x00000000, 0xe0030200, 0xc80f0001, 0x00000000, 0xe0020100, 0xc80f0000,
        0x00000000, 0xe0010000, 0xc80f8000, 0x00006c00, 0xa100ff00, 0x00000000, 0x00000000,
        0x00000000,
    ];

    /// Whether the module decorates a variable as built-in `built_in` (OpDecorate _ BuiltIn _)
    fn declares_built_in(spirv: &[u32], built_in: u32) -> bool {
        const DECORATE: u32 = 4 << 16 | 71;
        spirv
            .windows(4)
            .any(|w| w[0] == DECORATE && w[2] == value::DECORATION_BUILT_IN && w[3] == built_in)
    }

    #[test]
    fn straight_line_pixel_prologue_loads_only_live_interpolants() {
        let control = ControlConstants {
            param_gen: 1,
            ..Default::default()
        };
        let mut b = Builder::new(Stage::Pixel, 0b111, &control);
        b.declare_param_gen_inputs();
        b.initial_register(0); // Replaced by the generated position.
        b.initial_register(1);
        let zero = b.m.float_constant(0.0);
        let one = b.m.float_constant(1.0);
        b.prologue(zero, one);
        for input in &b.stage_interface.inputs {
            let location = input.location;
            let loaded = b
                .body
                .iter()
                .any(|(op, args)| op == op::LOAD && args[2] == input.variable);
            assert_eq!(loaded, location == 1 || (register_array() && location == 2));
        }
        if !register_array() {
            assert_eq!(b.registers_reached, 0);
            let input = b.stage_interface.inputs[1].variable;
            let value = b.initial[1].unwrap();
            assert!(b
                .body
                .iter()
                .any(|i| i == (op::LOAD, &[b.vec4, value, input])));
        }
    }

    #[test]
    fn param_gen_loads_the_pixel_position_into_its_register() {
        let with = ControlConstants {
            param_gen: 1,
            ..ControlConstants::default()
        };
        let translated = translate(&FABLE_DOWNSAMPLE, Stage::Pixel, 0, 0, 0, &with).unwrap();
        validate(&translated.spirv);
        assert!(declares_built_in(
            &translated.spirv,
            value::BUILT_IN_FRAG_COORD
        ));
        assert!(declares_built_in(
            &translated.spirv,
            value::BUILT_IN_FRONT_FACING
        ));
        assert!(!declares_built_in(
            &translated.spirv,
            value::BUILT_IN_POINT_COORD
        ));
        let point = ControlConstants {
            param_gen: with.param_gen | PARAM_GEN_POINT_COORD,
            ..with
        };
        let point = translate(&FABLE_DOWNSAMPLE, Stage::Pixel, 0, 0, 0, &point).unwrap();
        validate(&point.spirv);
        assert!(declares_built_in(&point.spirv, value::BUILT_IN_POINT_COORD));
        let without = translate(
            &FABLE_DOWNSAMPLE,
            Stage::Pixel,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        assert!(!declares_built_in(
            &without.spirv,
            value::BUILT_IN_FRAG_COORD
        ));
    }

    #[test]
    fn param_gen_rejects_registers_outside_the_pixel_register_file() {
        for param_gen in [REGISTERS + 1, 256 | PARAM_GEN_POINT_COORD] {
            let control = ControlConstants {
                param_gen,
                ..ControlConstants::default()
            };
            assert!(matches!(
                translate(&FABLE_DOWNSAMPLE, Stage::Pixel, 0, 0, 0, &control),
                Err(error) if error.contains("PARAM_GEN position register"),
            ));
        }
    }

    // Each executable clause carries at most six sample instructions.
    pub(crate) fn sample_program(samples: &[(u32, [u32; 3])]) -> Vec<u32> {
        let clauses = samples.len().div_ceil(6);
        let start = clauses.div_ceil(2);
        let mut words = vec![0; (start + samples.len()) * 3];
        for (i, block) in samples.chunks(6).enumerate() {
            let opcode = if i + 1 == clauses { 2u128 } else { 1 };
            let n = block.len();
            let sequence = (0..n).fold(0u128, |v, i| v | 1 << (i * 2));
            let cf = opcode << 44 | sequence << 16 | (n as u128) << 12 | (start + i * 6) as u128;
            let (i0, i1, i2) = (i / 2 * 3, i / 2 * 3 + 1, i / 2 * 3 + 2);
            if i % 2 == 0 {
                words[i0] |= cf as u32;
                words[i1] |= (cf >> 32) as u32;
            } else {
                words[i1] |= (cf << 16) as u32;
                words[i2] |= (cf >> 16) as u32;
            }
        }
        for (i, &(constant, [mag, min, mip])) in samples.iter().enumerate() {
            let at = (start + i) * 3;
            words[at] = FETCH_TEXTURE | constant << 20;
            // Identity result swizzle, TEX uses the constant's anisotropy and volume filters.
            words[at + 1] =
                0x688 | mag << 12 | min << 14 | mip << 16 | 7 << 18 | 7 << 21 | 3 << 24 | 3 << 26;
        }
        words
    }

    #[test]
    fn reserved_fetch_selector_is_rejected_even_when_x_is_preserved() {
        let mut words = sample_program(&[(0, [3, 3, 3])]);
        // Keep X and place the reserved selector in W.
        words[4] = (words[4] & !0xfff) | 0o6217;
        let control = ControlConstants::default();
        let shader = DecodedShader::new(&words);
        let inspected = inspect::inspect_interface(&shader, Stage::Pixel, &control, 0, 0);
        let translated = translate(&words, Stage::Pixel, 0, 0, 0, &control);
        for error in [inspected.err(), translated.err()] {
            assert_eq!(error.as_deref(), Some("fetch destination select 6"));
        }
    }

    fn sample_export(constant: u32) -> Vec<u32> {
        let mut words = sample_program(&[(constant, [3, 3, 3])]);
        words[0] += 1 << 12; // Include the export in EXEC_END.
        words.extend([0xc80f8000, 0, 0xc2000000]); // Export R0 to color 0.
        words
    }

    #[test]
    fn cube_bilinear_weights_translate_and_inspect() {
        let mut words = sample_export(0);
        // Replace opcode FETCH_TEXTURE (1) with FETCH_GET_WEIGHTS (0x13) on texture slot 0.
        words[3] = (words[3] & !0x1F) | FETCH_GET_WEIGHTS;
        let control = ControlConstants::default();
        let cubes = 1u32 << 0;
        let inspected = super::inspect::inspect_interface(
            &DecodedShader::new(&words),
            Stage::Pixel,
            &control,
            0,
            cubes,
        )
        .unwrap()
        .expect("cube TEX_GET_WEIGHTS should be inspectable");
        let translated = translate(&words, Stage::Pixel, 1, cubes, 0, &control).unwrap();
        validate(&translated.spirv);
        assert_eq!(inspected.textures, translated.textures);
    }

    #[test]
    fn masked_fetch_warns_only_for_implicit_derivatives() {
        let control = ControlConstants::default();
        // A guard on the enclosing EXEC or on the fetch itself masks the sample.
        const EXEC_END: u32 = 2;
        const COND_PRED_EXEC_END: u32 = 6;
        for (opcode, predicated, gradients, expected) in [
            (EXEC_END, false, false, false),
            (EXEC_END, true, false, true),
            (EXEC_END, true, true, false),
            (COND_PRED_EXEC_END, false, false, true),
            (COND_PRED_EXEC_END, false, true, false),
        ] {
            let mut words = sample_export(4);
            words[1] = opcode << 12;
            words[4] |= (1 << 28) | (u32::from(predicated) << 31); // USE_COMP_LOD, predicate
            words[5] = u32::from(gradients); // USE_REG_GRADIENTS.
            let decoded = DecodedShader::new(&words);
            let inspected = inspect::inspect_interface(&decoded, Stage::Pixel, &control, 0, 0)
                .unwrap()
                .unwrap();
            let translated = translate(&words, Stage::Pixel, 1, 0, 0, &control).unwrap();
            validate(&translated.spirv);
            for shader in [inspected, translated] {
                let implicit = shader
                    .notes
                    .iter()
                    .any(|note| note.starts_with("implicit-LOD"));
                assert_eq!(implicit, expected);
            }
        }
    }

    #[test]
    fn shader_sampler_bias_uses_each_sampling_ops_lod_operand() {
        use crate::spirv::value::{IMAGE_OPERANDS_BIAS, IMAGE_OPERANDS_LOD};

        let mut words = sample_export(4);
        let control = ControlConstants::default();
        for implicit in [false, true] {
            if implicit {
                words[4] |= 1 << 28; // USE_COMP_LOD.
            }
            for limit in [None, Some(4.0)] {
                let device = DeviceOptions {
                    sampler_lod_bias_limit: limit,
                    ..DeviceOptions::default()
                };
                let module =
                    translate_for_device(&words, Stage::Pixel, 1, 0, 0, &control, device).unwrap();
                validate(&module.spirv);
                let mut instructions = module.spirv[5..].iter().as_slice();
                let mut sampling = Vec::new();
                let mut decoded_bias = 0;
                while !instructions.is_empty() {
                    let size = (instructions[0] >> 16) as usize;
                    let opcode = instructions[0] as u16;
                    match opcode {
                        op::IMAGE_SAMPLE_IMPLICIT_LOD | op::IMAGE_SAMPLE_EXPLICIT_LOD => {
                            sampling.push((opcode, instructions[..size].get(5).copied()));
                        }
                        op::BIT_FIELD_S_EXTRACT => decoded_bias += 1,
                        _ => {}
                    }
                    instructions = &instructions[size..];
                }
                let expected = if implicit {
                    (
                        op::IMAGE_SAMPLE_IMPLICIT_LOD,
                        limit.map(|_| IMAGE_OPERANDS_BIAS),
                    )
                } else {
                    (op::IMAGE_SAMPLE_EXPLICIT_LOD, Some(IMAGE_OPERANDS_LOD))
                };
                assert_eq!(sampling, [expected]);
                assert_eq!(decoded_bias, usize::from(limit.is_some()));
            }
        }
    }

    #[test]
    fn shader_sampler_bindings_deduplicate_the_same_use_but_split_overrides() {
        let words = sample_program(&[
            (4, [0, 0, 3]),
            (4, [1, 1, 3]),
            (4, [0, 0, 3]),
            (5, [3, 3, 3]),
        ]);
        let control = ControlConstants::default();
        let translated = translate(&words, Stage::Pixel, 0, 0, 0, &control).unwrap();
        assert_eq!(translated.textures, [4, 5]);
        let bindings = &translated.texture_bindings;
        assert_eq!(bindings.len(), 3);
        assert_eq!(bindings[0].constant, 4);
        assert_eq!(bindings[1].constant, 4);
        assert_ne!(bindings[0].sampler, bindings[1].sampler);
        assert_eq!(bindings[2].sampler, Default::default());
    }

    #[test]
    fn sampler_override_overflow_keeps_the_legacy_texture_layout() {
        let words = sample_program(&[
            (2, [0, 0, 0]),
            (2, [0, 0, 1]),
            (2, [0, 0, 2]),
            (2, [0, 1, 0]),
            (2, [1, 0, 0]),
        ]);
        let control = ControlConstants::default();
        let translated = translate(&words, Stage::Vertex, 0, 0, 0, &control).unwrap();
        assert_eq!(
            translated.texture_bindings,
            [TextureBinding {
                constant: 2,
                sampler: SamplerOverride::default()
            }]
        );
    }

    #[test]
    fn a_full_stage_can_reuse_its_last_texture_binding() {
        for (stage, limit) in [
            (Stage::Vertex, VERTEX_TEXTURES),
            (Stage::Pixel, PIXEL_TEXTURES),
        ] {
            let mut samples: Vec<_> = (0..limit).map(|slot| (slot, [0; 3])).collect();
            samples.push((limit - 1, [0; 3]));
            let words = sample_program(&samples);
            let shader = translate(&words, stage, 0, 0, 0, &ControlConstants::default()).unwrap();
            assert_eq!(shader.sampler_mode, SamplerMode::Instruction);
            assert_eq!(shader.texture_bindings.len(), limit as usize);
            assert!(shader.textures.into_iter().eq(0..limit));
            assert_eq!(shader.texture_mask, (1 << limit) - 1);
        }
    }

    pub(crate) fn sampler_overflow_program() -> Vec<u32> {
        // A second filter for t0 needs a 17th binding in instruction mode.
        let samples: Vec<_> = (0..PIXEL_TEXTURES)
            .map(|slot| (slot, [0, 0, 0]))
            .chain([(0, [1, 1, 1])])
            .collect();
        sample_program(&samples)
    }

    #[test]
    fn sampler_overflow_retries_all_sixteen_legacy_fragment_slots() {
        let words = sampler_overflow_program();
        let control = ControlConstants::default();
        let fallback = translate(&words, Stage::Pixel, 0, 0, 0, &control).unwrap();
        let decoded = DecodedShader::new(&words);
        let inspected = inspect_interface(&decoded, Stage::Pixel, &control, 0, 0)
            .unwrap()
            .unwrap();
        assert_eq!(inspected.sampler_mode, SamplerMode::FetchConstants);
        let legacy = translate_decoded(
            &decoded,
            Stage::Pixel,
            0,
            0,
            0,
            &control,
            DeviceOptions::default(),
            inspected.sampler_mode,
        )
        .unwrap();
        assert_eq!(legacy.interface_difference(&inspected), None);
        assert_eq!(fallback.texture_bindings, legacy.texture_bindings);
        assert_eq!(fallback.texture_bindings.len(), PIXEL_TEXTURES as usize);
        assert_eq!(fallback.spirv, legacy.spirv);
    }

    #[test]
    fn texture_constants_used_matches_translated_textures() {
        let translated = translate(
            &FABLE_DOWNSAMPLE,
            Stage::Pixel,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        let used: Vec<u32> = texture_constants_used(&FABLE_DOWNSAMPLE)
            .into_iter()
            .map(|(constant, cond)| {
                assert_eq!(cond, None);
                constant
            })
            .collect();
        assert_eq!(used, translated.textures);
        assert!(texture_constants_used(&VERTEX).is_empty());
    }

    #[test]
    fn repeated_texture_gain_and_uniform_loads_are_cached() {
        let translated = translate(
            &FABLE_DOWNSAMPLE,
            Stage::Pixel,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        validate(&translated.spirv);
        let uniform_loads = translated
            .spirv
            .windows(4)
            .filter(|w| (w[0] & 0xFFFF) == u32::from(op::LOAD) && (w[0] >> 16) == 4)
            .count();
        assert!(
            uniform_loads < 16,
            "unexpectedly many loads: {uniform_loads}"
        );
    }

    #[test]
    fn extended_exec_translates_vertex_exports_above_slot_511() {
        const FIRST_EXPORT: usize = 0x201;
        let mut words = vec![0; 3 * (FIRST_EXPORT + 2)];
        let exec = 1u128 << 44 | 1 << 12 | 2;
        let end = 2u128 << 44 | 2 << 12 | FIRST_EXPORT as u128;
        let clauses = exec | end << 48;
        words[0] = clauses as u32;
        words[1] = (clauses >> 32) as u32;
        words[2] = (clauses >> 64) as u32;
        // The final clause writes position (62) and the first interpolant (0).
        words[3 * FIRST_EXPORT..][..6]
            .copy_from_slice(&[0xc80f803e, 0, 0xc2000000, 0xc80f8000, 0, 0xc2000000]);
        let translated =
            translate(&words, Stage::Vertex, 0, 0, 0, &ControlConstants::default()).unwrap();
        assert_eq!(translated.interpolants, 1);
        validate(&translated.spirv);
    }

    #[test]
    fn float24_pixel_depth_declares_both_raster_input_and_depth_output() {
        for depth_output in [
            DepthOutput::Native,
            DepthOutput::Float24,
            DepthOutput::Float24Less,
        ] {
            let enabled = depth_output != DepthOutput::Native;
            let control = ControlConstants {
                depth_output,
                ..ControlConstants::default()
            };
            let ps = translate(&NULL_PIXEL_SHADER, Stage::Pixel, 0, 0, 0, &control).unwrap();
            validate(&ps.spirv);
            const EXECUTION_MODE: u32 = 3 << 16 | 16;
            let has_mode = |mode| {
                ps.spirv
                    .windows(3)
                    .any(|w| w[0] == EXECUTION_MODE && w[2] == mode)
            };
            assert_eq!(has_mode(value::EXECUTION_MODE_DEPTH_REPLACING), enabled);
            assert_eq!(
                has_mode(value::EXECUTION_MODE_DEPTH_LESS),
                depth_output == DepthOutput::Float24Less
            );
            for builtin in [value::BUILT_IN_FRAG_COORD, value::BUILT_IN_FRAG_DEPTH] {
                assert_eq!(declares_built_in(&ps.spirv, builtin), enabled);
            }
        }
    }

    #[test]
    fn only_unbiased_depth_variants_export_clip_distances() {
        for enabled in [false, true] {
            let control = ControlConstants {
                clip_unbiased_depth: enabled,
                ..ControlConstants::default()
            };
            let translated = translate(&VERTEX, Stage::Vertex, 0, 0, 0, &control).unwrap();
            validate(&translated.spirv);
            let mut instructions = &translated.spirv[5..];
            let mut clip_output = false;
            while !instructions.is_empty() {
                let size = (instructions[0] >> 16) as usize;
                let instruction = &instructions[..size];
                if instruction[0] as u16 == op::DECORATE
                    && instruction[2..]
                        == [value::DECORATION_BUILT_IN, value::BUILT_IN_CLIP_DISTANCE]
                {
                    clip_output = true;
                }
                instructions = &instructions[size..];
            }
            assert_eq!(clip_output, enabled);
        }
    }

    #[test]
    fn nfs_vertex_shader_translates_and_validates() {
        let translated = translate(
            &VERTEX,
            Stage::Vertex,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        assert_eq!(translated.vertex_slots, vec![0]);
        assert_eq!(translated.interpolants, 1);
        validate(&translated.spirv);
    }

    /// Positions captured for `EVENT_WRITE_EXT` (`capture_position`): the vertex shader stays
    /// valid, declares transform feedback (capability 53, execution mode Xfb 11) and puts the
    /// position in buffer `POSITION_CAPTURE_BUFFER` at offset 0 with a vec4 stride; a pixel
    /// shader is left alone
    #[test]
    fn captured_position_is_a_transform_feedback_output() {
        let control = ControlConstants {
            capture_position: true,
            ..ControlConstants::default()
        };
        let translated = translate(&VERTEX, Stage::Vertex, 0, 0, 0, &control).unwrap();
        validate(&translated.spirv);
        let words = &translated.spirv;
        let has = |opcode: u32, operands: &[u32]| {
            (0..words.len()).any(|i| {
                words[i] & 0xFFFF == opcode
                    && words.get(i + 1..i + 1 + operands.len()).is_some_and(|w| {
                        w.iter()
                            .zip(operands)
                            .all(|(a, b)| b == &u32::MAX || a == b)
                    })
            })
        };
        const OP_CAPABILITY: u32 = 17;
        const OP_EXECUTION_MODE: u32 = 16;
        const OP_DECORATE: u32 = 71;
        assert!(has(OP_CAPABILITY, &[value::CAPABILITY_TRANSFORM_FEEDBACK]));
        assert!(has(
            OP_EXECUTION_MODE,
            &[u32::MAX, value::EXECUTION_MODE_XFB]
        ));
        assert!(has(
            OP_DECORATE,
            &[
                u32::MAX,
                value::DECORATION_XFB_BUFFER,
                POSITION_CAPTURE_BUFFER
            ]
        ));
        assert!(has(
            OP_DECORATE,
            &[
                u32::MAX,
                value::DECORATION_XFB_STRIDE,
                POSITION_CAPTURE_STRIDE
            ]
        ));
        let plain = translate(
            &VERTEX,
            Stage::Vertex,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        assert!(!plain.spirv.windows(2).any(
            |w| w[0] & 0xFFFF == OP_CAPABILITY && w[1] == value::CAPABILITY_TRANSFORM_FEEDBACK
        ));
    }

    #[test]
    fn hardware_patch_vertex_shader_is_a_valid_evaluation_stage() {
        let control = ControlConstants {
            patch: PATCH_ON | PATCH_QUAD | PATCH_HARDWARE,
            ..ControlConstants::default()
        };
        let translated = translate(&VERTEX, Stage::Vertex, 0, 0, 0, &control).unwrap();
        assert!(translated.tessellated);
        // OpEntryPoint TessellationEvaluation
        assert!(translated.spirv.windows(2).any(
            |w| (w[0] & 0xFFFF) == 15 && w[1] == value::EXECUTION_MODEL_TESSELLATION_EVALUATION
        ));
        validate(&translated.spirv);
        let grid = ControlConstants {
            patch: PATCH_ON | PATCH_QUAD,
            ..ControlConstants::default()
        };
        assert!(
            !translate(&VERTEX, Stage::Vertex, 0, 0, 0, &grid)
                .unwrap()
                .tessellated
        );
    }

    #[test]
    fn null_pixel_shader_is_empty_and_has_no_kill() {
        let translated = translate(
            &NULL_PIXEL_SHADER,
            Stage::Pixel,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        validate(&translated.spirv);
        assert!(translated.textures.is_empty());
        assert_eq!(translated.colors, 0);
        assert_eq!(translated.constants, 0);
        assert!(!translated
            .spirv
            .iter()
            .any(|&w| (w & 0xFFFF) == u32::from(op::KILL)));
    }

    #[test]
    fn indexed_vertex_sources_keep_the_interface_and_remove_fetch_branches() {
        let translate = |indexed_vertex_buffers| {
            translate_for_device(
                &VERTEX,
                Stage::Vertex,
                0,
                0,
                0,
                &ControlConstants::default(),
                DeviceOptions {
                    indexed_vertex_buffers,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let (original, indexed) = (translate(false), translate(true));
        validate(&original.spirv);
        validate(&indexed.spirv);
        assert_eq!(original.interface_difference(&indexed), None);
        let count = |words: &[u32], op: u16| {
            let mut n = 0;
            let mut i = 5;
            while i < words.len() {
                n += usize::from(words[i] as u16 == op);
                i += (words[i] >> 16) as usize;
            }
            n
        };
        for opcode in [op::BRANCH_CONDITIONAL, op::PHI, op::LOAD] {
            assert!(count(&indexed.spirv, opcode) < count(&original.spirv, opcode));
        }
    }

    #[test]
    fn position_metadata_preserves_the_fetch_number_sign() {
        let signed = translate(
            &VERTEX,
            Stage::Vertex,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        assert!(signed.position_signed);
        let mut unsigned_words = VERTEX;
        unsigned_words[10] &= !(1 << 12);
        let unsigned = translate(
            &unsigned_words,
            Stage::Vertex,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        assert!(!unsigned.position_signed);
        assert_eq!(signed.position_format, unsigned.position_format);
        assert_eq!(signed.position_fetch, unsigned.position_fetch);
    }

    /// Every shader listing in `FREY_SHADER_DIR` (frey-run FREY_DUMP_SHADERS; private data,
    /// so not in the repository): translate, validate, report what is missing.
    #[test]
    fn dumped_shaders_translate() {
        let Ok(directory) = std::env::var("FREY_SHADER_DIR") else {
            return;
        };
        let mut failures = Vec::new();
        let mut entries: Vec<_> = std::fs::read_dir(&directory).unwrap().flatten().collect();
        entries.sort_by_key(|entry| entry.file_name());
        // Vertex shaders first: pixel shaders are built against all interpolants
        for entry in entries {
            let name = entry.file_name().to_string_lossy().into_owned();
            let text = std::fs::read_to_string(entry.path()).unwrap();
            let words: Vec<u32> = text
                .split("-- raw slots")
                .nth(1)
                .unwrap_or("")
                .lines()
                .filter_map(|line| line.split_once(": "))
                .flat_map(|(_, rest)| {
                    rest.split_whitespace()
                        .map(|word| u32::from_str_radix(word, 16).unwrap())
                        .collect::<Vec<_>>()
                })
                .collect();
            let stage = if name.starts_with("ps") {
                Stage::Pixel
            } else {
                Stage::Vertex
            };
            match translate(&words, stage, 0, 0, 0, &ControlConstants::default()) {
                Ok(translated) => {
                    validate(&translated.spirv);
                    eprintln!(
                        "ok   {name}: textures {:?} vertex slots {:?}",
                        translated.textures, translated.vertex_slots
                    );
                    for note in &translated.notes {
                        eprintln!("note {name}: {note}");
                    }
                }
                Err(reason) => failures.push(format!("fail {name}: {reason}")),
            }
        }
        for failure in &failures {
            eprintln!("{failure}");
        }
    }

    /// Fallout: New Vegas's lighting pixel shader (ps 4ab4214e): a loop over the lights made
    /// of jumps — clause 5 jumps past it to 10, clause 9 back to 6 while the predicate is false
    const NEW_VEGAS_LIGHT_LOOP: [u32; 210] = [
        0x00096009, 0x600f1200, 0x12000000, 0x00003015, 0x60181000, 0x56000000, 0x0000501e,
        0x400a1000, 0xb0000000, 0x00006023, 0x60291200, 0x12000000, 0x0000402f, 0x40061000,
        0xb0000000, 0x00011033, 0x00001200, 0xc4000000, 0x00006034, 0x603a1200, 0x10000000,
        0x00001040, 0x40111200, 0xb0000000, 0x00002041, 0x20431200, 0x22000000, 0x10187001,
        0x1f1fffc8, 0x00004000, 0xc80f000d, 0x046c6c00, 0xa580fe00, 0xc8080000, 0x00bebe00,
        0xf0030300, 0xc8080001, 0x00bebe00, 0xf0010100, 0xc8060009, 0x00bc1bb1, 0x8b07fefe,
        0x58840100, 0x00bebe1b, 0xf0020281, 0x58470008, 0x001bc0c6, 0xa1011680, 0x5887000e,
        0x00c6c01b, 0xa1001680, 0xa847070c, 0x001bc0c3, 0xc1010116, 0xa827070b, 0x00c6c083,
        0xc1000216, 0xc8040000, 0x00c5c56c, 0xd10909fe, 0xa8180701, 0x04c6c643, 0x8000fe16,
        0xa0840900, 0x001bc61b, 0xe0010081, 0x5817090a, 0x001bc0c6, 0xe1000380, 0x74070009,
        0x00651c6c, 0xc1090914, 0xc8010001, 0x18bebe00, 0xf0080100, 0xc8020001, 0x18bebe00,
        0xf00e0200, 0xc8040001, 0x18bebe00, 0xf0070300, 0xc8040000, 0x18bebe00, 0xf0090100,
        0xc8040000, 0x18c66c00, 0xa200fe00, 0x14870d0d, 0x18c6c0c6, 0x810015fe, 0x00400000,
        0x00000061, 0xc2000014, 0xc8040000, 0x00c66c00, 0xa300ff00, 0x30400000, 0x000000c6,
        0xe2000000, 0xc8080000, 0x00c61b00, 0xe5000d00, 0x70000000, 0x0000001b, 0xe2000000,
        0x00800000, 0x0000001b, 0xe200000d, 0x5c08000d, 0x001bc61b, 0xa00dfe00, 0xc8070001,
        0xa4c0c000, 0xa0041600, 0xc8080000, 0x00bebe00, 0xf0010100, 0xc8010002, 0x00bebe00,
        0xf00a0100, 0xc8020002, 0x00bebe00, 0xf00b0100, 0x4c140102, 0xa0bebe1b, 0xd00c0116,
        0xa0820001, 0x00b4b41b, 0xf0020280, 0xc9080000, 0x006c1b00, 0xe1010000, 0xc8080000,
        0x041b1bc6, 0xcb0000fe, 0x58210101, 0x00c61bb1, 0xe5000d81, 0xc80e0001, 0x0076b100,
        0xe1020100, 0xc9020001, 0x00bec300, 0xf0090100, 0xc8080000, 0x00b11b00, 0xe1010000,
        0x6c080000, 0x001b6c6c, 0xa200fe01, 0xc807000d, 0xa01bc0c0, 0xab00150d, 0x10080001,
        0x1f1ff4c8, 0x00004000, 0xc8080006, 0x00c66c00, 0x25fe0300, 0xc8070001, 0x00c0c000,
        0xa00d0000, 0xc80b0000, 0x00b8b400, 0xe1000600, 0xc80b0000, 0x00696200, 0xe1000100,
        0xc8070001, 0x04b81bb8, 0xeb000500, 0xc8070006, 0x04b8c600, 0xa000fe00, 0xc8070002,
        0x04106200, 0xe0000500, 0xc8070006, 0x00c01bb8, 0xeb060500, 0xc80b0000, 0x00c01b10,
        0xeb020500, 0xc8070001, 0x02b41000, 0xe0010000, 0xc80b0000, 0x00c0c610, 0xab010300,
        0x70070006, 0x02b4101b, 0xe0060006, 0xc80b0000, 0x00621b63, 0xab060300, 0xb8100600,
        0x01000082, 0xc2000003, 0xc8000000, 0x006c6c00, 0x79fe0600, 0xa8400000, 0x00000042,
        0xc2000003, 0xc80f8000, 0x00d0d000, 0xe2000000, 0x00000000, 0x00000000, 0x00000000,
    ];

    #[test]
    fn a_jump_back_becomes_a_loop() {
        let translated = translate(
            &NEW_VEGAS_LIGHT_LOOP,
            Stage::Pixel,
            0,
            0,
            0,
            &ControlConstants::default(),
        )
        .unwrap();
        validate(&translated.spirv);
        const LOOP_MERGE: u32 = 4 << 16 | op::LOOP_MERGE as u32;
        assert!(translated.spirv.contains(&LOOP_MERGE));
    }

    /// Shadow of Mordor's shadowed light (ps 74d6165e): its blur loops over rows (clauses
    /// 2..=7) and inside them over columns (4..=5), both made of jumps back
    const MORDOR_SHADOW_BLUR: [u32; 99] = [
        0x00002007, 0x40091000, 0xb0000000, 0x00002009, 0x40061000, 0xb0000000, 0x0090600b,
        0x40041000, 0xb0000000, 0x00003011, 0x40021000, 0xb0000000, 0x0000200a, 0x1014b000,
        0x12000000, 0x00042015, 0x00001200, 0xc4000000, 0x00006017, 0x301d1200, 0x22000000,
        0x20480202, 0x036c6c6c, 0x26000080, 0x70020003, 0x066c6c1b, 0x22000002, 0xc8080002,
        0x02b1b100, 0x26000000, 0x70040003, 0x06b1b11b, 0x22000002, 0xc8090003, 0x00c5b000,
        0xa0030100, 0xc8090003, 0x0018b0b0, 0xab030402, 0x30183061, 0x0f1ffffb, 0x00004000,
        0xb4400300, 0x00000042, 0xe20000ff, 0xc8080002, 0x00b1c600, 0x66000300, 0x6c040002,
        0x006cc61b, 0xe0030202, 0xb4200300, 0x00000041, 0xe20000ff, 0xc8080002, 0x006cb100,
        0x66000300, 0x6c000000, 0x0000001b, 0xe2000002, 0x20400200, 0x0100006c, 0xe2000080,
        0xc8030002, 0x00b0b000, 0xa1020300, 0x10083041, 0x0f1ff688, 0x00004000, 0xa8210202,
        0x041b6c02, 0xa003ff00, 0x14010002, 0x00b16c6c, 0xe1020200, 0x0d110002, 0x006cc61b,
        0xa1020001, 0xc80f0003, 0x006c0000, 0xab020203, 0xc8010002, 0x006c1b00, 0xe1000300,
        0x14070001, 0x001bc01b, 0xe1010103, 0x0c870303, 0x00c0c01b, 0xe1010301, 0xc80e0002,
        0x001b0100, 0xe1030000, 0xc80f8000, 0x00000000, 0xe0030200, 0x00000000, 0x00000000,
        0x00000000,
    ];

    #[test]
    fn a_jump_loop_inside_a_jump_loop_is_emitted_too() {
        let control = ControlConstants::default();
        let translated = translate(&MORDOR_SHADOW_BLUR, Stage::Pixel, 0, 0, 0, &control).unwrap();
        validate(&translated.spirv);
        const LOOP_MERGE: u32 = 4 << 16 | op::LOOP_MERGE as u32;
        let loops = translated.spirv.iter().filter(|&&word| word == LOOP_MERGE);
        assert_eq!(loops.count(), 2);
    }

    fn pack_cf_slots(clauses: &[u64]) -> Vec<u32> {
        let mut words = Vec::new();
        for pair in clauses.chunks(2) {
            let low = u128::from(pair[0]);
            let high = u128::from(pair.get(1).copied().unwrap_or(0));
            let slot = low | (high << 48);
            words.push(slot as u32);
            words.push((slot >> 32) as u32);
            words.push((slot >> 64) as u32);
        }
        words
    }

    fn cf_exec(opcode: u64, address: u64, count: u64) -> u64 {
        (opcode << 44) | (count << 12) | address
    }

    #[test]
    fn scalar_and_shared_exports_match_inspection_for_every_opcode() {
        let control = ControlConstants::default();
        let exec = cf_exec(CfOpcode::ExecEnd as u64, 1, 1);
        for opcode in 0..SCALAR_OPCODES.len() as u32 {
            // Scalar W alone, shared W, then a disjoint vector RGB write.
            for vector_mask in [0, 8, 7] {
                let mut words = pack_cf_slots(&[exec]);
                let export = 1 << 15 | vector_mask << 16 | 8 << 20 | opcode << 26;
                words.extend([export, 0, 1 << 29]);
                let decoded = DecodedShader::new(&words);
                let fast = inspect_interface(&decoded, Stage::Pixel, &control, 0, 0);
                let full = translate(&words, Stage::Pixel, 1, 0, 0, &control);
                match (fast, full) {
                    (Ok(Some(a)), Ok(b)) => assert_eq!(a.interface_difference(&b), None),
                    (Err(a), Err(b)) => assert_eq!(a, b),
                    _ => panic!("scalar opcode {opcode}, vector mask {vector_mask}"),
                }
            }
        }
    }

    fn cf_loop(opcode: u64, address: u64, loop_id: u64) -> u64 {
        (opcode << 44) | (loop_id << 16) | address
    }

    fn cf_cond_jmp(target: u64, predicated: bool, condition: bool) -> u64 {
        (11u64 << 44) | (u64::from(condition) << 42) | (u64::from(predicated) << 14) | target
    }

    #[test]
    fn loop_budget_counts_nested_bodies_and_respects_the_enclosing_range() {
        let start = Cf(cf_loop(7, 0, 0));
        let end = Cf(cf_loop(8, 0, 0));
        let exec = Cf(cf_exec(1, 0, 1));
        let clauses = [start, start, exec, end, exec, end];
        let mut control = ControlConstants::default();
        control.loops[0] = 2;
        let plan = |end, emitted, skip| {
            loops::LoopPlan::new(
                &clauses,
                &[],
                0..end,
                &control,
                skip,
                emitted,
                false,
                RuntimeLoops::default(),
            )
        };
        // Two copies of (two inner instructions + one outer instruction).
        let remaining = MAX_EMITTED_INSTRUCTIONS - 6;
        assert_eq!(plan(6, remaining, None).unwrap().instructions, 6);
        assert!(plan(6, remaining + 1, None).is_err());
        assert!(plan(5, 0, None).is_err());
        let skipped = plan(6, MAX_EMITTED_INSTRUCTIONS, Some(SkipKnown::Exactly(6))).unwrap();
        assert_eq!((skipped.count, skipped.instructions), (0, 0));
    }

    #[test]
    fn a_loop_too_long_to_unroll_is_kept_as_a_spirv_loop() {
        let mut clauses = [
            Cf(cf_loop(7, 0, 0)),
            Cf(cf_exec(1, 0, 1)),
            Cf(cf_loop(8, 0, 0)),
        ];
        let mut control = ControlConstants::default();
        control.loops[0] = 150;
        let plan = |clauses: &[Cf]| {
            loops::LoopPlan::new(
                clauses,
                &[],
                0..3,
                &control,
                None,
                0,
                false,
                RuntimeLoops::default(),
            )
            .map(|plan| (plan.structured, plan.count, plan.instructions))
        };
        assert_eq!(plan(&clauses), Ok((true, 150, 1)));
        // The program's end inside the body: no SPIR-V loop, and 150 copies are too many
        clauses[1] = Cf(cf_exec(2, 0, 1));
        assert!(matches!(plan(&clauses), Err(e) if e.contains("loop of 150")));
    }

    #[test]
    fn excessive_nested_loop_cost_cannot_wrap_under_the_budget() {
        let mut clauses = vec![Cf(cf_loop(7, 0, 0)); 12];
        clauses.push(Cf(cf_exec(1, 0, 1)));
        clauses.extend([Cf(cf_loop(8, 0, 0)); 12]);
        let mut control = ControlConstants::default();
        control.loops[0] = MAX_UNROLLED_ITERATIONS;
        let plan = loops::LoopPlan::new(
            &clauses,
            &[],
            0..clauses.len(),
            &control,
            None,
            0,
            false,
            RuntimeLoops::default(),
        );
        assert!(matches!(plan, Err(e) if e.contains("unrolled loops past")));
    }

    #[test]
    fn only_a_jump_to_an_earlier_clause_requires_loop_translation() {
        for target in [0, 1, 2] {
            let words = pack_cf_slots(&[
                cf_cond_jmp(2, false, true),
                cf_cond_jmp(target, true, true),
                cf_exec(2, 2, 0),
            ]);
            let decoded = DecodedShader::new(&words);
            assert_eq!(decoded.jumps == Jumps::IncludesBackEdge, target == 0);
        }
    }

    #[test]
    fn loop_counter_relative_constants_index_by_al_in_unrolled_and_spirv_loops() {
        // Clauses: 0: LOOP_START(loop_id=0), 1: EXEC(slot=2, cnt=1), 2: LOOP_END, 3: EXEC_END(slot=3, cnt=1)
        let mut words = pack_cf_slots(&[
            cf_loop(7, 2, 0),
            cf_exec(1, 2, 1),
            cf_loop(8, 1, 0),
            cf_exec(2, 3, 1),
        ]);
        // Slot 2: ADDv R0.xyzw = R0.xyzw, C10[aL].xyzw (const_0_relative bit 63 = 1, aL mode bit 61 = 0)
        // vector_opcode=0 (ADDv), src1=R0 (select bit 95=1), src2=C10 (select bit 94=0, index 10)
        // scalar_opcode=50 (RETAIN_PREV, mask=0)
        let add_al: u128 =
            (50u128 << 26) | (0xFu128 << 16) | (1u128 << 63) | (1u128 << 95) | (10u128 << 72);
        // Slot 3: MAXv export0.xyzw = R0, R0
        let export_r0: u128 = (50u128 << 26)
            | (0xFu128 << 16)
            | (1u128 << 15)
            | (2u128 << 88)
            | (1u128 << 95)
            | (1u128 << 94);
        for slot in [add_al, export_r0] {
            words.push(slot as u32);
            words.push((slot >> 32) as u32);
            words.push((slot >> 64) as u32);
        }

        // Unrolled loop: count=2 (< SPIRV_LOOP_MIN_ITERATIONS, body_size=1) -> static C10, C11
        let mut unrolled_ctrl = ControlConstants::default();
        unrolled_ctrl.loops[0] = 2 | (1 << 16);
        let unrolled = translate(&words, Stage::Pixel, 0, 0, 0, &unrolled_ctrl).unwrap();
        validate(&unrolled.spirv);
        const LOOP_MERGE: u32 = 4 << 16 | op::LOOP_MERGE as u32;
        assert!(!unrolled.spirv.contains(&LOOP_MERGE));
        assert_eq!(unrolled.constants_used, [u64::MAX; 4]);
        let inspected = inspect::inspect_interface(
            &DecodedShader::new(&words),
            Stage::Pixel,
            &unrolled_ctrl,
            0,
            0,
        )
        .unwrap()
        .unwrap();
        assert_eq!(inspected.constants_used, unrolled.constants_used);
        const OP_CONSTANT_I32: u32 = 4 << 16 | op::CONSTANT as u32;
        for expected in [PIXEL_STAGE_FIRST + 10, PIXEL_STAGE_FIRST + 11] {
            assert!(
                unrolled
                    .spirv
                    .windows(4)
                    .any(|w| w[0] == OP_CONSTANT_I32 && w[3] == expected),
                "unrolled aL loop must load constant slot {expected}"
            );
        }

        // SPIR-V loop: count=4, start=1, step=2 -> dynamic loop with OpLoopMerge
        let mut spirv_ctrl = ControlConstants::default();
        spirv_ctrl.loops[0] = 4 | (1 << 8) | (2 << 16);
        let looped = translate(&words, Stage::Pixel, 0, 0, 0, &spirv_ctrl).unwrap();
        validate(&looped.spirv);
        assert!(looped.spirv.contains(&LOOP_MERGE));
        assert_eq!(looped.constants_used, [u64::MAX; 4]);
    }

    #[test]
    fn unrolled_loop_resets_intra_loop_skip_between_iterations() {
        // Clauses:
        // 0: LOOP_START(close=4, id=0)
        // 1: EXEC(slot=3, cnt=1) -> PRED_SETEs p0 = (R0.w == 0)
        // 2: COND_JMP(target=4, predicated=true, cond=true)
        // 3: EXEC(slot=4, cnt=1) -> ADDv R0 = R0, C0
        // 4: LOOP_END(target=1, id=0)
        // 5: EXEC_END(slot=5, cnt=1) -> MAXv export0 = R0, R0
        let mut words = pack_cf_slots(&[
            cf_loop(7, 4, 0),
            cf_exec(1, 3, 1),
            cf_cond_jmp(4, true, true),
            cf_exec(1, 4, 1),
            cf_loop(8, 1, 0),
            cf_exec(2, 5, 1),
        ]);
        // Slot 3: MAXv (no write) + PRED_SETEs (scalar_opcode=34) on R0
        let pred_set: u128 =
            (34u128 << 26) | (2u128 << 88) | (1u128 << 95) | (1u128 << 94) | (1u128 << 93);
        // Slot 4: ADDv R0 = R0, C0
        let add_c0: u128 = (50u128 << 26) | (0xFu128 << 16) | (1u128 << 95);
        // Slot 5: MAXv export0 = R0, R0
        let export_r0: u128 = (50u128 << 26)
            | (0xFu128 << 16)
            | (1u128 << 15)
            | (2u128 << 88)
            | (1u128 << 95)
            | (1u128 << 94);
        for slot in [pred_set, add_c0, export_r0] {
            words.push(slot as u32);
            words.push((slot >> 32) as u32);
            words.push((slot >> 64) as u32);
        }

        let mut ctrl = ControlConstants::default();
        ctrl.loops[0] = 2 | (1 << 16);
        let translated = translate(&words, Stage::Pixel, 0, 0, 0, &ctrl).unwrap();
        validate(&translated.spirv);
        // Must NOT emit a SPIR-V loop (body_size=2 < SPIRV_LOOP_MIN_BODY), and must emit
        // at least one S_LESS_THAN_EQUAL comparison for resetting `skip <= close` between iterations.
        const LOOP_MERGE: u32 = 4 << 16 | op::LOOP_MERGE as u32;
        const S_LE: u32 = 5 << 16 | op::S_LESS_THAN_EQUAL as u32;
        assert!(!translated.spirv.contains(&LOOP_MERGE));
        assert!(translated.spirv.contains(&S_LE));
    }
}

/// Adds `what` to a shader's notes unless it is there already
fn note_once(notes: &mut Vec<&'static str>, what: &'static str) {
    if !notes.contains(&what) {
        notes.push(what);
    }
}

/// Debugging (env FREY_PREDICATE_BRANCHES=1): pixel shaders' predicates and jumps as branches,
/// as before the lane mask (`Builder::when_active`), to compare frames
fn predicate_branches() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FREY_PREDICATE_BRANCHES").is_some())
}

/// Debugging (env FREY_IGNORE_REG_LOD=1): USE_REG_LOD fetches at the computed LOD, as before
/// TEX_SET_TEX_LOD was applied, to compare frames
fn ignore_register_lod() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FREY_IGNORE_REG_LOD").is_some())
}

/// Debugging (env FREY_REGISTER_ARRAY=1): registers in a function-scope array again (loads
/// and stores), as before SSA registers, to compare driver compile times
fn register_array() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FREY_REGISTER_ARRAY").is_some())
}

fn no_kill() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FREY_NO_KILL").is_some())
}

fn ps_show_at() -> Option<u32> {
    static AT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *AT.get_or_init(|| {
        std::env::var("FREY_PS_SHOW_AT").ok().and_then(|text| {
            let text = text.trim_start_matches("0x");
            u32::from_str_radix(text, 16).ok()
        })
    })
}

fn depth_export_one() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FREY_DEPTH_EXPORT_ONE").is_some())
}
